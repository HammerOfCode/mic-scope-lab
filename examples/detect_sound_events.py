"""Run Mic Scope's local event detector on short PCM WAV clips."""

import argparse
from pathlib import Path
import wave

import numpy as np

from sound_events import EVENT_INTERVAL_SECONDS, EVENT_WINDOW_SECONDS, MIN_SCORE, EventDetector


MAX_DURATION_SECONDS = 30
MAX_SAMPLE_RATE = 192_000
MAX_FILE_BYTES = MAX_SAMPLE_RATE * MAX_DURATION_SECONDS * 4 + 8192
SAMPLE_DIR = Path(__file__).with_name("event_samples")


def load_wave(path):
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("Choose a WAV clip at most 30 seconds long.")
    with wave.open(str(path), "rb") as clip:
        channels = clip.getnchannels()
        rate = clip.getframerate()
        frames = clip.getnframes()
        if channels not in (1, 2) or clip.getsampwidth() != 2:
            raise ValueError("Use a mono or stereo 16-bit PCM WAV.")
        if not 8_000 <= rate <= MAX_SAMPLE_RATE or not 0 < frames <= rate * MAX_DURATION_SECONDS:
            raise ValueError("Use a nonempty WAV up to 30 seconds at 8-192 kHz.")
        raw = clip.readframes(frames)
    if len(raw) != frames * channels * 2:
        raise ValueError("The WAV ends before its frame count.")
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


def summarize(events):
    return ", ".join(f"{label} {score:.1%}" for label, score in events) or "no target event"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="*", type=Path, help="Local PCM WAV clips. Defaults to the bundled WAV samples.")
    parser.add_argument("--windows", action="store_true", help="Show each audio window as well as the highest scores.")
    args = parser.parse_args()
    clips = args.clips or sorted(SAMPLE_DIR.glob("*.wav"))
    if not clips:
        parser.error("Provide a WAV clip or add a sample in examples/event_samples.")
    detector = EventDetector()
    print(f"Model scores shown at or above {MIN_SCORE:.0%}.")
    for path in clips:
        try:
            waveform, rate = load_wave(path)
        except (OSError, EOFError, ValueError, wave.Error) as error:
            parser.exit(1, f"{path.name}: {error}\n")
        peak_scores = {}
        for start, end, events in detect_windows(detector, waveform, rate):
            if args.windows:
                print(f"  {start:.3f}-{end:.3f} s  {summarize(events)}")
            for label, score in events:
                peak_scores[label] = max(peak_scores.get(label, 0.0), score)
        ranked = sorted(peak_scores.items(), key=lambda event: event[1], reverse=True)
        print(f"{path.name}: {summarize(ranked)}")


if __name__ == "__main__":
    main()
