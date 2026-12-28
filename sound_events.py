"""Offline YAMNet sound event estimates from short mono audio windows."""

from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np


EVENT_WINDOW_SECONDS = 0.975
EVENT_INTERVAL_SECONDS = 0.5
SAMPLE_RATE = 16_000
SAMPLES = 15_600
MIN_SCORE = 0.25
MODEL_SHA256 = "10c95ea3eb9a7bb4cb8bddf6feb023250381008177ac162ce169694d05c317de"

EVENT_CLASSES = {
    "Crying": ("Crying, sobbing", "Baby cry, infant cry", "Whimper"),
    "Coughing": ("Cough",),
    "Shouting": ("Shout", "Bellow", "Yell", "Children shouting", "Screaming"),
    "Alarm": ("Alarm", "Alarm clock", "Car alarm", "Smoke detector, smoke alarm", "Fire alarm"),
    "Siren": ("Siren", "Civil defense siren", "Police car (siren)", "Ambulance (siren)",
              "Fire engine, fire truck (siren)"),
}


class EventDetector:
    def __init__(self):
        self.interpreter = None

    def load(self):
        from ai_edge_litert.interpreter import Interpreter

        model_path = Path(__file__).resolve().parent / "assets" / "yamnet.tflite"
        model = model_path.read_bytes()
        if sha256(model).hexdigest() != MODEL_SHA256:
            raise ValueError("YAMNet model failed its integrity check")
        with ZipFile(BytesIO(model)) as archive:
            labels = archive.read("yamnet_label_list.txt").decode("utf-8").splitlines()
        self.groups = {name: [labels.index(label) for label in matches]
                       for name, matches in EVENT_CLASSES.items()}
        interpreter = Interpreter(model_content=model, num_threads=1)
        interpreter.allocate_tensors()
        self.waveform_index = interpreter.get_input_details()[0]["index"]
        self.scores_index = interpreter.get_output_details()[0]["index"]
        self.interpreter = interpreter

    def classify(self, waveform, rate):
        from scipy.signal import resample_poly

        rate = round(rate)
        if rate != SAMPLE_RATE:
            factor = math.gcd(rate, SAMPLE_RATE)
            waveform = resample_poly(waveform, SAMPLE_RATE // factor, rate // factor)
        waveform = waveform[-SAMPLES:]
        if len(waveform) < SAMPLES:
            waveform = np.pad(waveform, (SAMPLES - len(waveform), 0))
        waveform = np.clip(waveform, -1, 1).astype(np.float32, copy=False)
        if float(np.mean(waveform * waveform)) < 10 ** (-65 / 10):
            return []

        if self.interpreter is None:
            self.load()
        self.interpreter.set_tensor(self.waveform_index, waveform)
        self.interpreter.invoke()
        scores = self.interpreter.get_tensor(self.scores_index).ravel()
        estimates = [(label, float(scores[indices].max())) for label, indices in self.groups.items()]
        return sorted(((label, score) for label, score in estimates if score >= MIN_SCORE),
                      key=lambda event: event[1], reverse=True)

    def classify_inputs(self, inputs):
        return {index: self.classify(waveform, rate) for index, waveform, rate in inputs}
