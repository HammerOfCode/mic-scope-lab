"""Native Mic Scope desktop window."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import math
import sys
import time
import tkinter as tk
from tkinter import ttk

import numpy as np
import sounddevice as sd

from audio_analysis import GATE_DB, MAX_PITCH, MIN_PITCH, measure
from capture import InputCapture, input_devices
from sound_events import EVENT_INTERVAL_SECONDS, EVENT_WINDOW_SECONDS, EventDetector
from scope_plots import (MEL_COLOR_MAX_DB, MEL_COLOR_MIN_DB, draw_envelope,
                         draw_fft, draw_mel_image, draw_mel_key, mel_ticks, plot_axes)
from spectrum import BUFFER_SECONDS, HISTORY_SECONDS as MEL_SECONDS, MAX_FREQUENCY, Spectrum
from ui_theme import DesktopTheme, GAP, INSET, SIGNAL_COLORS, THEMES
from wav_event_dialog import WavEventDialog
from wav_events import SAMPLE_DIR, highest_scores, inspect_wav


HISTORY_SECONDS = 10
MEASURE_SECONDS = 0.075
SCOPE_WINDOW_SECONDS = 0.08



def format_db(level):
    return f"{level:.1f} dBFS" if math.isfinite(level) else "−∞ dBFS"


@dataclass
class Channel:
    panel: ttk.Frame
    selector: ttk.Combobox
    input_channel: ttk.Combobox
    metrics: list[ttk.Label]
    events: ttk.Label
    source: InputCapture | None = None
    source_channel: int = 0
    samples: np.ndarray | None = None
    rate: float = 0
    frames: int = 0
    audible: int = 0
    pitched: int = 0
    last_event_text: str = ""
    last_event_time: float = -math.inf
    spectrum: Spectrum | None = None
    history: deque = field(default_factory=deque)

    def reset(self, source=None, source_channel=0, frequency_limit=MAX_FREQUENCY):
        self.source = source
        self.source_channel = source_channel
        self.samples = None
        self.rate = source.sample_rate if source else 0
        self.spectrum = Spectrum(self.rate, frequency_limit) if source else None
        self.frames = self.audible = self.pitched = 0
        self.last_event_text = ""
        self.last_event_time = -math.inf
        self.history.clear()
        self.events.configure(text="—")
        for label in self.metrics:
            label.configure(text="—")

    def update(self, snapshot, now, update_pitch):
        if snapshot is None:
            return
        buffer, frames, _ = snapshot
        self.samples = buffer[-round(self.rate * SCOPE_WINDOW_SECONDS):, self.source_channel]
        if self.spectrum is not None:
            self.spectrum.update(buffer[:, self.source_channel], frames)
        if not update_pitch or frames == self.frames:
            return

        self.frames = frames
        rms, peak, pitch = measure(self.samples, self.rate)
        self.audible += rms >= GATE_DB
        self.pitched += pitch is not None
        self.history.append((now, pitch))
        while self.history and self.history[0][0] < now - HISTORY_SECONDS:
            self.history.popleft()
        values = (
            f"{pitch:.1f} Hz" if pitch is not None else "—",
            f"{self.pitched / self.audible:.0%}" if self.audible else "—",
            format_db(rms),
            format_db(peak),
        )
        for label, value in zip(self.metrics, values):
            label.configure(text=value)


def draw_wave(canvas, channel, color, window_ms, zoom):
    ticks = ((0, f"−{window_ms} ms", "w"), (0.5, f"−{window_ms // 2} ms", "center"), (1, "0 ms", "e"))
    limit = 1 / zoom
    levels = ((0, f"+{limit:g}"), (0.5, "0"), (1, f"−{limit:g}"))
    axes = plot_axes(canvas, levels, ticks, 8)
    if channel.samples is None:
        return
    count = round(channel.rate * window_ms / 1000)
    samples = channel.samples[-count:]
    draw_envelope(canvas, samples, axes, color, zoom)


def pitch_position(hz):
    return 1 - math.log(hz / MIN_PITCH) / math.log(MAX_PITCH / MIN_PITCH)


def draw_pitch(canvas, channels, now):
    y_ticks = [(pitch_position(hz), str(hz)) for hz in (1000, 500, 250, 125, 60)]
    x_ticks = ((0, "−10 s", "w"), (0.5, "−5 s", "center"), (1, "Now", "e"))
    left, top, span, depth = plot_axes(canvas, y_ticks, x_ticks, 10)
    for index, channel in enumerate(channels):
        color = SIGNAL_COLORS[index]
        runs = []
        run = []
        previous = -math.inf
        for sample_time, pitch in channel.history:
            fraction = 1 - (now - sample_time) / HISTORY_SECONDS
            if pitch is None or fraction < 0 or sample_time - previous > MEASURE_SECONDS * 2.5:
                if run:
                    runs.append(run)
                    run = []
            if pitch is not None and fraction >= 0:
                run.extend((left + fraction * span, top + pitch_position(pitch) * depth))
            previous = sample_time
        if run:
            runs.append(run)
        for run in runs:
            if len(run) == 2:
                x, y = run
                canvas.create_rectangle(x - 1, y - 1, x + 1, y + 1, fill=color, outline="")
            else:
                canvas.create_line(*run, fill=color, width=2, dash=(5, 3) if index else ())


def draw_mel(canvas, spectrum, frequency_limit):
    x_ticks = ((0, f"−{MEL_SECONDS} s", "w"), (0.5, f"−{MEL_SECONDS / 2:g} s", "center"), (1, "Now", "e"))
    axes = plot_axes(canvas, mel_ticks(frequency_limit), x_ticks, 6)
    if spectrum is not None:
        draw_mel_image(canvas, spectrum.mel_history(), axes)

class MicScope:
    def __init__(self, root):
        self.root = root
        self.root.title("Mic Scope 1.8.1")
        self.root.geometry("1060x780")
        self.root.minsize(760, 600)
        self.theme = DesktopTheme(root)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.running = False
        self.plot_time = 0
        self.last_measure = -math.inf
        self.last_drop_count = 0
        self.frequency_limit = MAX_FREQUENCY
        self.last_frequency_draw = -math.inf
        self.live_message = ""
        self.api = ""
        self.devices = []
        self.captures = []
        self.compare = False
        self.after_id = None
        self.enable_events = tk.BooleanVar(value=True)
        self.event_detector = EventDetector()
        self.event_executor = ThreadPoolExecutor(max_workers=1)
        self.event_future = None
        self.last_event = -math.inf
        self.events_failed = False
        self.window = tk.StringVar(value="20 ms")
        self.zoom = tk.StringVar(value="1×")

        self.build_ui()
        self.theme.update_native(self.root)
        self.update_comparison_layout()
        self.load_devices()

    def build_ui(self):
        header = ttk.Frame(self.root, style="Top.TFrame", padding=(INSET, 8))
        header.pack(fill="x")
        ttk.Label(header, text="Mic Scope", style="Title.TLabel").pack(side="left")
        toolbar = ttk.Frame(header, style="Top.TFrame")
        toolbar.pack(side="right")
        ttk.Label(toolbar, text="Theme", style="Top.TLabel").pack(side="left")
        self.theme_choice = ttk.Combobox(toolbar, values=tuple(THEMES), state="readonly", width=6)
        self.theme_choice.set("Light")
        self.theme_choice.pack(side="left", padx=(GAP, INSET))
        self.theme_choice.bind("<<ComboboxSelected>>", self.change_theme)
        self.wav_button = ttk.Button(toolbar, text="Open WAV", command=self.open_wav)
        self.wav_button.pack(side="left", padx=(0, GAP))
        self.action = ttk.Button(toolbar, text="Start capture", style="Primary.TButton",
                                 command=self.toggle_capture)
        self.action.pack(side="left")
        ttk.Separator(self.root).pack(fill="x")

        body = ttk.Frame(self.root, padding=(INSET, GAP))
        body.pack(fill="both", expand=True)
        input_tools = ttk.Frame(body)
        input_tools.pack(fill="x", pady=(0, GAP))
        ttk.Label(input_tools, text="Microphone inputs", style="Section.TLabel").pack(side="left")
        input_actions = ttk.Frame(input_tools)
        input_actions.pack(side="right")
        self.event_option = ttk.Checkbutton(input_actions, text="Detect sound events",
                                            variable=self.enable_events)
        self.event_option.pack(side="left", padx=(0, INSET))
        self.compare_button = ttk.Button(input_actions, text="Add microphone", command=self.toggle_comparison)
        self.compare_button.pack(side="left")

        self.inputs = ttk.Frame(body)
        self.inputs.pack(fill="x", pady=(0, GAP))
        self.channels = []
        for index, name in enumerate(("A", "B")):
            self.inputs.columnconfigure(index, weight=1, uniform="input")
            panel = ttk.Frame(self.inputs)
            panel.grid(row=0, column=index, sticky="nsew", padx=(0, GAP) if index == 0 else (GAP, 0))
            selectors = ttk.Frame(panel)
            selectors.pack(fill="x", pady=(0, GAP))
            ttk.Label(selectors, text=name, style="Strong.TLabel", width=2).pack(side="left")
            selector = ttk.Combobox(selectors, state="readonly", width=16)
            selector.pack(side="left", fill="x", expand=True)
            input_channel = ttk.Combobox(selectors, state="readonly", width=10)
            input_channel.pack(side="left", padx=(GAP, 0))
            selector.bind("<<ComboboxSelected>>", lambda _event, i=index: self.device_changed(i))
            input_channel.bind("<<ComboboxSelected>>", self.selection_changed)
            metrics = ttk.Frame(panel)
            metrics.pack(fill="x")
            labels = []
            for column, title in enumerate(("Pitch", "Pitch coverage", "RMS level", "Peak level")):
                metrics.columnconfigure(column, weight=1, uniform="metric")
                ttk.Label(metrics, text=title, style="Muted.TLabel").grid(row=0, column=column, sticky="w")
                value = ttk.Label(metrics, text="—", style="Metric.TLabel")
                value.grid(row=1, column=column, sticky="w")
                labels.append(value)
            event_row = ttk.Frame(panel)
            event_row.pack(fill="x", pady=(4, 0))
            ttk.Label(event_row, text="Sound events", style="Muted.TLabel").pack(side="left", padx=(0, GAP))
            event_text = ttk.Label(event_row, text="—", width=4, style="Strong.TLabel")
            event_text.pack(side="left", fill="x", expand=True)
            event_text.bind("<Configure>", lambda event: event.widget.configure(wraplength=max(1, event.width - 4)))
            self.channels.append(Channel(panel, selector, input_channel, labels, event_text))

        self.views = ttk.Notebook(body)
        self.views.pack(fill="both", expand=True)
        self.views.enable_traversal()
        graphs = ttk.Frame(self.views, padding=(0, GAP, 0, 0))
        self.views.add(graphs, text="Waveforms and pitch", underline=0)
        self.graphs = graphs
        graphs.columnconfigure(1, weight=1)
        for row, weight in ((1, 1), (2, 1), (4, 2)):
            graphs.rowconfigure(row, weight=weight, minsize=63)
        ttk.Label(graphs, text="Waveforms", style="Section.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w")
        window_row = ttk.Frame(graphs)
        window_row.grid(row=0, column=1, sticky="e")
        ttk.Label(window_row, text="Vertical zoom", style="Muted.TLabel").pack(side="left", padx=(0, GAP))
        zoom = ttk.Combobox(window_row, textvariable=self.zoom, values=("1×", "5×", "20×", "50×", "100×"),
                            width=5, state="readonly")
        zoom.pack(side="left", padx=(0, INSET))
        zoom.bind("<<ComboboxSelected>>", self.redraw)
        ttk.Label(window_row, text="Time window", style="Muted.TLabel").pack(side="left", padx=(0, GAP))
        timebase = ttk.Combobox(window_row, textvariable=self.window, values=("10 ms", "20 ms", "40 ms"),
                               width=7, state="readonly")
        timebase.pack(side="left")
        timebase.bind("<<ComboboxSelected>>", self.redraw)
        self.wave_canvases = [self.make_plot(graphs, index + 1, name)
                              for index, name in enumerate(("A", "B"))]
        self.second_wave = graphs.grid_slaves(row=2)
        ttk.Label(graphs, text="Pitch history", style="Section.TLabel").grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(GAP, 0))
        self.pitch_legend = ttk.Label(graphs, text="", style="Muted.TLabel")
        self.pitch_legend.grid(row=3, column=1, sticky="e", pady=(GAP, 0))
        self.pitch_canvas = self.make_plot(graphs, 4, "Hz")
        self.build_frequency_view()
        self.views.bind("<<NotebookTabChanged>>", self.redraw)

        ttk.Separator(body).pack(fill="x", pady=(GAP, 4))
        self.status = ttk.Label(body, text="", style="Status.TLabel", width=32)
        self.status.pack(fill="x")
        self.status.bind("<Configure>", lambda event: event.widget.configure(wraplength=max(1, event.width - 4)))
        ttk.Label(body, text="Pitch coverage counts frames above −55 dBFS. Audio stays in memory.",
                  style="Muted.TLabel").pack(fill="x")

    def build_frequency_view(self):
        page = ttk.Frame(self.views, padding=(0, GAP, 0, 0))
        self.frequency_page = page
        self.views.add(page, text="Spectrum and mel", underline=0)
        page.rowconfigure(1, weight=1)
        legend = ttk.Frame(page)
        legend.grid(row=0, column=0, columnspan=2, sticky="e")
        ttk.Label(legend, text=f"Mel power  −{abs(MEL_COLOR_MIN_DB)}", style="Muted.TLabel").pack(side="left")
        ramp = tk.Canvas(legend, width=64, height=10, highlightthickness=0)
        ramp.pack(side="left", padx=GAP)
        draw_mel_key(ramp)
        ttk.Label(legend, text=f"−{abs(MEL_COLOR_MAX_DB)} dBFS", style="Muted.TLabel").pack(side="left")

        self.frequency_panels = []
        self.spectrum_plots = []
        for index, name in enumerate("AB"):
            panel = ttk.Frame(page)
            panel.grid(row=1, column=index, sticky="nsew", padx=(0, 6) if index == 0 else (6, 0))
            panel.columnconfigure(0, weight=1)
            panel.rowconfigure(2, weight=1)
            panel.rowconfigure(4, weight=2)
            ttk.Label(panel, text=f"Microphone {name}", style="Section.TLabel").grid(row=0, column=0, sticky="w")
            ttk.Label(panel, text="Fourier spectrum (FFT) · dBFS / Hz", style="Muted.TLabel").grid(
                row=1, column=0, sticky="w")
            ttk.Label(panel, text="Mel spectrogram · Hz", style="Muted.TLabel").grid(row=3, column=0, sticky="w")
            fft, mel = (tk.Canvas(panel, width=100, height=62, highlightthickness=0) for _ in range(2))
            for canvas, row in ((fft, 2), (mel, 4)):
                canvas.grid(row=row, column=0, sticky="nsew")
                canvas.bind("<Configure>", self.redraw)
            self.frequency_panels.append(panel)
            self.spectrum_plots.append((fft, mel))

    def make_plot(self, parent, row, title):
        ttk.Label(parent, text=title, style="Strong.TLabel").grid(row=row, column=0, sticky="w", padx=(0, GAP))
        canvas = tk.Canvas(parent, width=100, height=60, highlightthickness=0)
        canvas.grid(row=row, column=1, sticky="nsew")
        canvas.bind("<Configure>", self.redraw)
        return canvas

    def change_theme(self, _event=None):
        self.theme.set(self.theme_choice.get())
        self.redraw()

    def report(self, message, error=False):
        self.status.configure(text=message, style="Error.TLabel" if error else "Status.TLabel")

    def load_devices(self):
        try:
            self.api, self.devices = input_devices()
        except sd.PortAudioError as error:
            self.report(f"Windows audio devices could not be listed. {error}", True)
        else:
            if self.devices:
                self.report(f"Choose an input and start capture. Audio system: {self.api}.")
            else:
                self.report("No recording inputs found. Connect a microphone and reopen Mic Scope.", True)
        choices = [f"{device.name} [{device.index}]" for device in self.devices]
        for channel in self.channels:
            channel.selector.configure(values=choices or ("No inputs found",))
            channel.selector.current(0)
            self.set_input_channels(channel)
        if not self.devices:
            for channel in self.channels:
                channel.selector.configure(state="disabled")
                channel.input_channel.configure(state="disabled")
            self.action.configure(state="disabled")
            self.compare_button.configure(state="disabled")

    def set_input_channels(self, channel, initial=0):
        index = channel.selector.current()
        count = self.devices[index].channels if self.devices else 1
        channel.input_channel.configure(values=[f"Channel {i + 1}" for i in range(count)])
        channel.input_channel.current(min(initial, count - 1))

    def device_changed(self, index):
        self.set_input_channels(self.channels[index])
        self.selection_changed()

    def update_comparison_layout(self):
        second = self.channels[1]
        self.compare_button.configure(text="Remove microphone" if self.compare else "Add microphone")
        self.pitch_legend.configure(text="A solid  /  B dashed · Last 10 seconds" if self.compare else "Last 10 seconds")
        self.inputs.columnconfigure(1, weight=int(self.compare), uniform="input" if self.compare else "")
        self.graphs.rowconfigure(2, weight=int(self.compare), minsize=63 if self.compare else 0)
        self.frequency_page.columnconfigure(0, weight=1, uniform="frequency")
        self.frequency_page.columnconfigure(1, weight=int(self.compare), uniform="frequency" if self.compare else "")
        for widget in (second.panel, self.frequency_panels[1], *self.second_wave):
            if self.compare:
                widget.grid()
            else:
                widget.grid_remove()

    def toggle_comparison(self):
        self.compare = not self.compare
        if self.compare:
            first, second = self.channels
            device = first.selector.current()
            other = next((index for index in range(len(self.devices)) if index != device), device)
            second.selector.current(other)
            split = int(other == device and first.input_channel.current() == 0)
            self.set_input_channels(second, initial=split)
        self.update_comparison_layout()
        self.selection_changed()

    def selection_changed(self, _event=None):
        if self.plot_time:
            for channel in self.channels:
                channel.reset()
            self.plot_time = 0
            self.redraw()
        self.report(f"Start capture to view the selected inputs. Audio system: {self.api}.")

    def open_wav(self):
        if not self.running:
            WavEventDialog(self.root, self.event_executor, self.event_detector)

    def toggle_capture(self):
        if self.running:
            self.stop("Capture stopped. Plots show the last captured data.")
        else:
            self.start()

    def start(self):
        active = self.channels if self.compare else self.channels[:1]
        selections = [(channel.selector.current(), channel.input_channel.current()) for channel in active]
        if len(selections) == 2 and selections[0] == selections[1]:
            self.report("Choose a different device or channel for Microphone B. A mono mix cannot be split.", True)
            return
        opened = {}
        events_enabled = self.enable_events.get()
        try:
            for index, device in enumerate(dict.fromkeys(device for device, _ in selections)):
                history = EVENT_WINDOW_SECONDS if events_enabled else BUFFER_SECONDS
                capture = InputCapture(self.devices[device], history)
                opened[device] = capture
                capture.stream.start()
        except sd.PortAudioError as error:
            self.release(opened.values())
            self.report(f"Recording input {index + 1} could not start. {error}", True)
            return

        self.captures = list(opened.values())
        self.frequency_limit = min(MAX_FREQUENCY, *(capture.sample_rate / 2 for capture in self.captures))
        for channel, (device, source_channel) in zip(active, selections):
            channel.reset(opened[device], source_channel, self.frequency_limit)
            channel.events.configure(text="Listening…" if events_enabled else "Off")
            channel.selector.configure(state="disabled")
            channel.input_channel.configure(state="disabled")
        if not self.compare:
            self.channels[1].reset()
        self.compare_button.configure(state="disabled")
        self.wav_button.configure(state="disabled")
        self.event_option.configure(state="disabled")
        self.action.configure(text="Stop capture")
        self.running = True
        self.last_measure = -math.inf
        self.last_event = -math.inf
        self.events_failed = False
        self.last_drop_count = 0
        rates = ", ".join(f"{name} channel {channel.source_channel + 1} at {channel.rate:,.0f} Hz"
                          for name, channel in zip("AB", active))
        wiring = "Shared stream." if self.compare and len(self.captures) == 1 else f"{self.api}."
        self.live_message = f"Capturing {rates}. {wiring}"
        self.report(self.live_message)
        self.tick()

    def tick(self):
        self.after_id = None
        now = time.monotonic()
        update_pitch = now - self.last_measure >= MEASURE_SECONDS
        self.update_event_readings(now)
        event_due = (self.enable_events.get() and not self.events_failed and self.event_future is None
                     and now - self.last_event >= EVENT_INTERVAL_SECONDS)
        snapshots = {}
        seconds = EVENT_WINDOW_SECONDS if event_due else BUFFER_SECONDS
        for index, capture in enumerate(self.captures, start=1):
            if not capture.stream.active:
                self.stop(f"Recording input {index} stopped responding. Check the connection and reopen Mic Scope.",
                          True)
                return
            snapshots[capture] = capture.snapshot(seconds)
        for channel in self.channels:
            channel.update(snapshots.get(channel.source), now, update_pitch)
        if update_pitch:
            self.last_measure = now
        if event_due:
            self.submit_event_windows(snapshots, now)
        dropped = sum(snapshot[2] for snapshot in snapshots.values() if snapshot is not None)
        if dropped != self.last_drop_count:
            self.last_drop_count = dropped
            self.report(f"{self.live_message} Dropped input buffers: {dropped}.")
        self.plot_time = now
        if not self.frequency_visible() or now - self.last_frequency_draw >= 0.065:
            self.redraw()
        self.after_id = self.root.after(33, self.tick)

    def submit_event_windows(self, snapshots, now):
        inputs = []
        for index, channel in enumerate(self.channels):
            snapshot = snapshots.get(channel.source)
            if snapshot is None:
                continue
            samples, _, _ = snapshot
            if len(samples) >= round(channel.rate * EVENT_WINDOW_SECONDS):
                inputs.append((index, samples[:, channel.source_channel], channel.rate))
        if inputs:
            self.last_event = now
            self.event_future = self.event_executor.submit(self.event_detector.classify_inputs, inputs)

    def update_event_readings(self, now):
        if self.event_future is None or not self.event_future.done():
            return
        future = self.event_future
        self.event_future = None
        try:
            result = future.result()
        except Exception:
            self.events_failed = True
            for channel in self.channels:
                if channel.source:
                    channel.events.configure(text="Detector unavailable")
            return
        for index, events in result.items():
            channel = self.channels[index]
            if events:
                channel.last_event_text = ", ".join(f"{label} {score:.0%}" for label, score in events)
                channel.last_event_time = now
                text = channel.last_event_text
            elif now - channel.last_event_time < 2:
                text = f"Recent: {channel.last_event_text}"
            else:
                text = "No target sound detected"
            channel.events.configure(text=text)

    def frequency_visible(self):
        return self.views.select() == str(self.frequency_page)

    def redraw(self, _event=None):
        if self.frequency_visible():
            self.last_frequency_draw = time.monotonic()
            count = 2 if self.compare else 1
            for channel, (fft, mel), color in zip(self.channels[:count], self.spectrum_plots, SIGNAL_COLORS):
                if fft.winfo_width() > 1:
                    draw_fft(fft, channel.spectrum, self.frequency_limit, color)
                    draw_mel(mel, channel.spectrum, self.frequency_limit)
            return
        window_ms = int(self.window.get().split()[0])
        zoom = int(self.zoom.get().removesuffix("×"))
        for canvas, channel, color in zip(self.wave_canvases, self.channels, SIGNAL_COLORS):
            draw_wave(canvas, channel, color, window_ms, zoom)
        draw_pitch(self.pitch_canvas, self.channels, self.plot_time)

    @staticmethod
    def release(mics):
        for mic in mics:
            if mic:
                try:
                    mic.close()
                except sd.PortAudioError:
                    continue

    def stop(self, message, error=False):
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        self.running = False
        if self.event_future is not None:
            self.event_future.cancel()
            self.event_future = None
        self.release(self.captures)
        self.captures.clear()
        for channel in self.channels:
            channel.source = None
            channel.selector.configure(state="readonly")
            channel.input_channel.configure(state="readonly")
        self.compare_button.configure(state="normal")
        self.wav_button.configure(state="normal")
        self.event_option.configure(state="normal")
        self.action.configure(text="Start capture")
        self.report(message, error)

    def close(self):
        if self.running:
            self.stop("Capture stopped.")
        self.event_executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        detector = EventDetector()
        detector.load()
        expected = {"yell.wav": "Shouting", "cough.wav": "Coughing", "alarm.wav": "Alarm", "siren.wav": "Siren"}
        for filename, label in expected.items():
            analysis = inspect_wav(detector, SAMPLE_DIR / filename)
            scores = highest_scores(analysis.windows)
            if not analysis.mel.size or not analysis.fft_at(analysis.duration / 2).size:
                sys.exit(f"Missing visual analysis in bundled {filename}")
            if label not in dict(scores):
                sys.exit(f"Missing {label} detection in bundled {filename}")
        sys.exit(0)
    root = tk.Tk()
    app = MicScope(root)
    root.mainloop()
