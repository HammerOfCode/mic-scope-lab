"""Read short WAV clips and run the same event detector used for live capture."""

from dataclasses import dataclass
from pathlib import Path
import wave

import numpy as np

from sound_events import EVENT_INTERVAL_SECONDS, EVENT_WINDOW_SECONDS
from spectrum import MAX_FREQUENCY, Spectrum


MAX_DURATION_SECONDS = 30
MAX_SAMPLE_RATE = 192_000
MAX_FILE_BYTES = MAX_SAMPLE_RATE * MAX_DURATION_SECONDS * 4 + 8192
SAMPLE_DIR = Path(__file__).resolve().parent / "examples" / "event_samples"
SAMPLES = {"Yell": "yell.wav", "Cough": "cough.wav", "Alarm": "alarm.wav", "Siren": "siren.wav"}


class WavReadError(ValueError):
    """A WAV is unavailable or outside the supported input limits."""


def load_wave(path):
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise WavReadError("Choose a WAV clip at most 30 seconds long.")
        with wave.open(str(path), "rb") as clip:
            channels = clip.getnchannels()
            rate = clip.getframerate()
            frames = clip.getnframes()
            if channels not in (1, 2) or clip.getsampwidth() != 2:
                raise WavReadError("Use a mono or stereo 16-bit PCM WAV.")
            if not 8_000 <= rate <= MAX_SAMPLE_RATE or not 0 < frames <= rate * MAX_DURATION_SECONDS:
                raise WavReadError("Use a nonempty WAV up to 30 seconds at 8-192 kHz.")
            raw = clip.readframes(frames)
    except (OSError, EOFError, wave.Error) as error:
        raise WavReadError("Could not read this file. Choose a mono or stereo 16-bit PCM WAV.") from error
    if len(raw) != frames * channels * 2:
        raise WavReadError("The WAV ends before its frame count.")
    waveform = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    return waveform.reshape(-1, channels).mean(axis=1) / 32768, rate


def detect_windows(detector, waveform, rate):
    window = round(EVENT_WINDOW_SECONDS * rate)
    hop = round(EVENT_INTERVAL_SECONDS * rate)
    ends = list(range(window, len(waveform), hop))
    ends.append(len(waveform))
    for end in ends:
        start = max(0, end - window)
        yield start / rate, end / rate, detector.classify(waveform[start:end], rate)


def analyze_wav(detector, path):
    waveform, rate = load_wave(path)
    return list(detect_windows(detector, waveform, rate))


@dataclass
class WavAnalysis:
    samples: np.ndarray
    rate: int
    windows: list
    spectrum: Spectrum
    mel: np.ndarray

    @property
    def duration(self):
        return len(self.samples) / self.rate

    def fft_at(self, seconds):
        center = min(len(self.samples), max(0, round(seconds * self.rate)))
        half = self.spectrum.size // 2
        start = center - half
        end = center + half
        frame = self.samples[max(0, start):min(len(self.samples), end)]
        frame = np.pad(frame, (max(0, -start), max(0, end - len(self.samples))))
        return self.spectrum.magnitude_db(self.spectrum.transform(frame))


def inspect_wav(detector, path):
    samples, rate = load_wave(path)
    spectrum = Spectrum(rate, min(MAX_FREQUENCY, rate / 2))
    columns = (len(samples) + spectrum.hop - 1) // spectrum.hop

    # Keep the spectrogram columns evenly aligned to the full WAV timeline.
    centers = ((np.arange(columns) + 0.5) * len(samples) / columns).astype(int)
    offsets = np.arange(spectrum.size)
    padded = np.pad(samples, (spectrum.size // 2, spectrum.size // 2))
    blocks = []
    for first in range(0, columns, 32):
        frames = padded[centers[first:first + 32, None] + offsets]
        blocks.append(spectrum.mel_db(spectrum.transform(frames)))

    windows = list(detect_windows(detector, samples, rate))
    return WavAnalysis(samples, rate, windows, spectrum, np.concatenate(blocks, axis=1))


def highest_scores(windows):
    peaks = {}
    for _, _, events in windows:
        for label, score in events:
            peaks[label] = max(peaks.get(label, 0.0), score)
    return sorted(peaks.items(), key=lambda event: event[1], reverse=True)


def summarize(events):
    return ", ".join(f"{label} {score:.1%}" for label, score in events) or "no target event"
