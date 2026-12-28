"""Native file-based sound event inspection."""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from sound_events import MIN_SCORE
from wav_events import SAMPLE_DIR, SAMPLES, WavReadError, highest_scores, inspect_wav, summarize
from wav_plots import WavPlots


class WavEventDialog:
    def __init__(self, parent, executor, detector):
        self.executor = executor
        self.detector = detector
        self.future = None
        self.poll_id = None
        self.rows = {}
        self.samples = {label: SAMPLE_DIR / file for label, file in SAMPLES.items()
                        if (SAMPLE_DIR / file).is_file()}

        self.window = tk.Toplevel(parent)
        self.window.title("WAV sound events")
        self.window.transient(parent)
        self.window.geometry("1010x690")
        self.window.minsize(820, 595)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.bind("<Escape>", lambda _event: self.close())
        body = ttk.Frame(self.window, padding=16)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(3, weight=1)

        controls = ttk.Frame(body)
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        self.browse_button = ttk.Button(controls, text="Browse for WAV…", command=self.browse)
        self.browse_button.pack(side="left")
        self.sample_choice = ttk.Combobox(controls, values=tuple(self.samples), state="readonly", width=12)
        self.sample_choice.set("Example clip")
        self.sample_choice.pack(side="left", padx=(12, 0))
        self.sample_choice.bind("<<ComboboxSelected>>", self.select_sample)
        if not self.samples:
            self.sample_choice.configure(state="disabled")

        self.message = ttk.Label(body, text="Choose a local WAV or a bundled example.", wraplength=500)
        self.message.grid(row=1, column=0, sticky="w", pady=(0, 4))
        self.summary = ttk.Label(body, text="", wraplength=500)
        self.summary.grid(row=2, column=0, sticky="w", pady=(0, 8))

        workspace = ttk.Frame(body)
        workspace.grid(row=3, column=0, sticky="nsew")
        workspace.columnconfigure(0, weight=1, minsize=430)
        workspace.columnconfigure(1, minsize=300)
        workspace.rowconfigure(0, weight=1)
        timeline = ttk.Frame(workspace)
        timeline.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        side = ttk.Frame(workspace)
        side.grid(row=0, column=1, sticky="nsew")
        side.rowconfigure(1, weight=1)
        side.rowconfigure(4, weight=1)
        self.plots = WavPlots(timeline, side, self.seek)
        ttk.Label(side, text="Analysis windows").grid(row=3, column=0, sticky="w", pady=(3, 4))

        table = ttk.Frame(side)
        table.grid(row=4, column=0, sticky="nsew")
        table.columnconfigure(0, weight=1)
        table.rowconfigure(0, weight=1)
        self.results = ttk.Treeview(table, columns=("window", "event", "score"), show="headings", height=9)
        self.results.heading("window", text="Time window (s)")
        self.results.heading("event", text="Sound event")
        self.results.heading("score", text="Score")
        self.results.column("window", width=112, stretch=False)
        self.results.column("event", width=116)
        self.results.column("score", width=59, stretch=False, anchor="e")
        self.results.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.results.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.results.configure(yscrollcommand=scroll.set)
        self.results.bind("<<TreeviewSelect>>", self.select_result)

        footer = ttk.Frame(body)
        footer.grid(row=4, column=0, sticky="ew", pady=(12, 0))
        ttk.Label(footer, text=f"Click a plot or event to move the FFT cursor. Scores shown at or above {MIN_SCORE:.0%}.").pack(side="left")
        ttk.Button(footer, text="Close", command=self.close).pack(side="right")

        self.window.wait_visibility()
        self.window.grab_set()
        self.browse_button.focus_set()

    def browse(self):
        options = {"parent": self.window, "title": "Open WAV", "filetypes": [("WAV audio", "*.wav")]}
        if self.samples:
            options["initialdir"] = str(SAMPLE_DIR)
        selection = filedialog.askopenfilename(**options)
        if selection:
            self.sample_choice.set("Example clip")
            self.analyze(Path(selection))

    def select_sample(self, _event):
        sample = self.samples.get(self.sample_choice.get())
        if sample is not None:
            self.analyze(sample)

    def analyze(self, path):
        if self.future is not None:
            return
        self.rows.clear()
        self.results.delete(*self.results.get_children())
        self.plots.show(None)
        self.summary.configure(text="")
        self.message.configure(text=f"Analyzing {path.name}…")
        self.browse_button.configure(state="disabled")
        self.sample_choice.configure(state="disabled")
        self.future = self.executor.submit(inspect_wav, self.detector, path)
        self.poll_id = self.window.after(50, self.poll, path.name)

    def poll(self, name):
        self.poll_id = None
        if not self.future.done():
            self.poll_id = self.window.after(50, self.poll, name)
            return
        future = self.future
        self.future = None
        self.browse_button.configure(state="normal")
        self.sample_choice.configure(state="readonly" if self.samples else "disabled")
        try:
            analysis = future.result()
        except WavReadError as error:
            self.message.configure(text=str(error))
            return
        except Exception:
            self.message.configure(text="Sound event analysis could not run. Check that the model is available.")
            return
        self.message.configure(text=f"{name} · {analysis.duration:.2f} seconds")
        peaks = highest_scores(analysis.windows)
        self.plots.show(analysis)
        self.summary.configure(text=f"Highest scores: {summarize(peaks)}" if peaks
                               else "No target event reached the display threshold.")
        for start, end, events in analysis.windows:
            interval = f"{start:.3f}–{end:.3f}"
            if not events:
                row = self.results.insert("", "end", values=(interval, "No target event", ""))
                self.rows[row] = (start, end, None)
            for label, score in events:
                row = self.results.insert("", "end", values=(interval, label, f"{score:.1%}"))
                self.rows[row] = (start, end, label)
        first = next((row for row, (_, _, label) in self.rows.items() if label is not None), None)
        if first:
            self.results.selection_set(first)
            self.results.see(first)

    def select_result(self, _event):
        selected = self.results.selection()
        if not selected or selected[0] not in self.rows:
            return
        start, end, label = self.rows[selected[0]]
        self.plots.select_time((start + end) / 2, (start, end, label) if label else None)

    def seek(self, seconds, key):
        if key is None:
            self.results.selection_remove(*self.results.selection())
        else:
            row = next(row for row, window in self.rows.items() if window == key)
            self.results.selection_set(row)
            self.results.see(row)
        self.plots.select_time(seconds, key)

    def close(self):
        if self.poll_id is not None:
            self.window.after_cancel(self.poll_id)
        if self.future is not None:
            self.future.cancel()
        self.window.destroy()
