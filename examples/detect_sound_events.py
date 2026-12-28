"""Run Mic Scope's local event detector on short PCM WAV clips."""

import argparse
from pathlib import Path

from sound_events import MIN_SCORE, EventDetector
from wav_events import SAMPLE_DIR, WavReadError, analyze_wav, highest_scores, summarize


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
            windows = analyze_wav(detector, path)
        except WavReadError as error:
            parser.exit(1, f"{path.name}: {error}\n")
        if args.windows:
            for start, end, events in windows:
                print(f"  {start:.3f}-{end:.3f} s  {summarize(events)}")
        print(f"{path.name}: {summarize(highest_scores(windows))}")


if __name__ == "__main__":
    main()
