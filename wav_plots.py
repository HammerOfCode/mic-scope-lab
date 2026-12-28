"""Synchronized WAV playback-free analysis plots for the desktop dialog."""

import tkinter as tk
from tkinter import ttk

from scope_plots import (MEL_COLOR_MAX_DB, MEL_COLOR_MIN_DB, draw_envelope,
                         draw_fft, draw_mel_image, draw_mel_key,
                         mel_ticks, plot_axes)
from sound_events import EVENT_CLASSES
from ui_theme import CHART_BACKGROUND, CHART_CURSOR, CHART_PLOT, CHART_TEXT, GAP, SIGNAL_COLORS, TRACK_LEFT


EVENT_COLORS = {
    "Crying": "#b9a4f5", "Coughing": "#73d7b0", "Shouting": "#ff9d9e",
    "Alarm": "#f7c96f", "Siren": "#79c9ff",
}


class WavPlots:
    def __init__(self, timeline, side, on_select):
        self.on_select = on_select
        self.analysis = None
        self.cursor = 0.0
        self.selection = None
        self.markers = {}
        self.axes = {}
        timeline.columnconfigure(0, weight=1)
        timeline.rowconfigure(1, weight=1)
        timeline.rowconfigure(5, weight=2)
        timeline.rowconfigure(3, minsize=86)
        side.columnconfigure(0, weight=1)

        self.wave = self.make_plot(timeline, 0, "Waveform", 85, self.draw_wave)
        self.events = self.make_plot(timeline, 2, "Detected event windows", 86, self.draw_events)
        self.mel = self.make_plot(timeline, 4, "Mel spectrogram · Hz", 120, self.draw_mel)
        self.fft = self.make_plot(side, 0, "Fourier spectrum (FFT) · dBFS / Hz", 124, self.draw_fft)
        self.cursor_label = ttk.Label(side, text="Load a WAV to inspect its FFT.", style="Muted.TLabel")
        self.cursor_label.grid(row=2, column=0, sticky="w", pady=(2, 10))
        scale = ttk.Frame(timeline)
        scale.grid(row=4, column=0, sticky="e")
        ttk.Label(scale, text=f"−{abs(MEL_COLOR_MIN_DB)}", style="Muted.TLabel").pack(side="left")
        key = tk.Canvas(scale, width=64, height=10, highlightthickness=0)
        key.pack(side="left", padx=GAP)
        draw_mel_key(key)
        ttk.Label(scale, text=f"−{abs(MEL_COLOR_MAX_DB)} dBFS", style="Muted.TLabel").pack(side="left")
        for canvas in (self.wave, self.events, self.mel):
            canvas.configure(takefocus=0, highlightthickness=2)
            canvas.bind("<Button-1>", self.click)
            for sequence in ("<Left>", "<Right>", "<Home>", "<End>"):
                canvas.bind(sequence, self.keyboard_seek)

    def make_plot(self, parent, row, title, height, draw):
        ttk.Label(parent, text=title, style="Section.TLabel").grid(row=row, column=0, sticky="w", pady=(6, 3))
        graph = tk.Canvas(parent, height=height, width=80, background=CHART_BACKGROUND, highlightthickness=0)
        graph.grid(row=row + 1, column=0, sticky="nsew")
        graph.bind("<Configure>", lambda _event: draw())
        return graph

    def show(self, analysis):
        self.analysis = analysis
        self.cursor = 0
        self.selection = None
        self.axes.clear()
        self.markers.clear()
        for canvas in (self.wave, self.events, self.mel, self.fft):
            canvas.delete("all")
        for canvas in (self.wave, self.events, self.mel):
            canvas.configure(takefocus=int(analysis is not None))
        if analysis is None:
            self.cursor_label.configure(text="Load a WAV to inspect its FFT.")
            return
        self.draw_wave()
        self.draw_events()
        self.draw_mel()
        self.select_time(0)

    def axes_for(self, canvas, ticks, time_labels=False):
        duration = self.analysis.duration
        x_ticks = [(i / 4, f"{duration * i / 4:.2f} s", "w" if i == 0 else "e" if i == 4 else "center")
                   for i in range(5)] if time_labels else ()
        axes = plot_axes(canvas, ticks, x_ticks, 4, left=TRACK_LEFT, bottom=21 if time_labels else 8)
        self.axes[canvas] = axes
        return axes

    def draw_wave(self):
        if self.analysis is None:
            return
        axes = self.axes_for(self.wave, ((0, "+1"), (0.5, "0"), (1, "−1")))
        draw_envelope(self.wave, self.analysis.samples, axes, SIGNAL_COLORS[0])
        self.draw_cursor(self.wave)

    def draw_events(self):
        if self.analysis is None:
            return
        present = {label for _, _, events in self.analysis.windows for label, _ in events}
        labels = [label for label in EVENT_CLASSES if label in present]
        ticks = [((i + 0.5) / len(labels), label) for i, label in enumerate(labels)]
        left, top, width, height = self.axes_for(self.events, ticks)
        self.markers.clear()
        if not labels:
            self.events.create_text(left + 8, top + height / 2, anchor="w",
                                    fill=CHART_TEXT, text="No target events detected")
        else:
            lane_height = height / len(labels)
            positions = {label: top + lane_height * (i + 0.5) for i, label in enumerate(labels)}
            extent = lane_height * 0.31
            for start, end, events in self.analysis.windows:
                for label, _ in events:
                    center = positions[label]
                    x1 = left + width * start / self.analysis.duration
                    x2 = left + width * end / self.analysis.duration
                    key = (start, end, label)
                    marker = self.events.create_rectangle(x1, center - extent, max(x1 + 1, x2), center + extent,
                                                          fill=EVENT_COLORS[label], outline=CHART_BACKGROUND)
                    self.markers[marker] = key
        self.draw_cursor(self.events)

    def draw_mel(self):
        if self.analysis is None:
            return
        axes = self.axes_for(self.mel, mel_ticks(self.analysis.spectrum.frequency_limit), time_labels=True)
        draw_mel_image(self.mel, self.analysis.mel, axes)
        self.draw_cursor(self.mel)

    def draw_fft(self):
        if self.analysis is not None:
            spectrum = self.analysis.spectrum
            draw_fft(self.fft, spectrum, spectrum.frequency_limit, SIGNAL_COLORS[0],
                     magnitude=self.analysis.fft_at(self.cursor))

    def draw_cursor(self, canvas):
        canvas.delete("cursor")
        left, top, width, height = self.axes[canvas]
        if canvas is self.events and self.selection is not None:
            for marker, key in self.markers.items():
                if key == self.selection:
                    canvas.create_rectangle(*canvas.coords(marker), outline=CHART_CURSOR,
                                            width=2, tags="cursor")
                    break
        x = left + width * self.cursor / self.analysis.duration
        if canvas is self.mel:
            canvas.create_line(x, top, x, top + height, fill=CHART_PLOT, width=3, tags="cursor")
        canvas.create_line(x, top, x, top + height, fill=CHART_CURSOR, dash=(4, 3), tags="cursor")

    def select_time(self, seconds, key=None):
        self.cursor = max(0, min(seconds, self.analysis.duration))
        self.selection = key
        self.cursor_label.configure(text=f"FFT centered at {self.cursor:.3f} s")
        for canvas in self.axes:
            self.draw_cursor(canvas)
        self.draw_fft()

    def click(self, event):
        canvas = event.widget
        if canvas not in self.axes:
            return
        left, top, width, height = self.axes[canvas]
        if not (left <= event.x <= left + width and top <= event.y <= top + height):
            return
        canvas.focus_set()
        for item in reversed(canvas.find_overlapping(event.x, event.y, event.x, event.y)):
            if canvas is self.events and item in self.markers:
                start, end, label = self.markers[item]
                self.on_select((start + end) / 2, (start, end, label))
                return
        position = (event.x - left) * self.analysis.duration / width
        self.on_select(position, None)


    def keyboard_seek(self, event):
        if self.analysis is None:
            return
        offsets = {"Left": -0.1, "Right": 0.1}
        times = {"Home": 0, "End": self.analysis.duration}
        self.on_select(times.get(event.keysym, self.cursor + offsets.get(event.keysym, 0)), None)
        return "break"
