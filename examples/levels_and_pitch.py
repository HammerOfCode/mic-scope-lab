"""Compare peak level, RMS level, and pitch on controlled signals."""

import numpy as np

from audio_analysis import GATE_DB, measure


SAMPLE_RATE = 48_000
FRAME_SECONDS = 0.08
FREQUENCY = 250


def main():
    time = np.arange(round(SAMPLE_RATE * FRAME_SECONDS)) / SAMPLE_RATE
    cycle = np.sin(2 * np.pi * FREQUENCY * time)
    impulse = np.zeros_like(cycle)
    impulse[len(impulse) // 2] = 0.25
    noise = np.random.default_rng(0).uniform(-0.25, 0.25, len(cycle))
    signals = {
        "Steady tone": 0.25 * cycle,
        "Single impulse": impulse,
        "Quiet tone": 0.001 * cycle,
        "Broadband noise": noise,
    }

    print(f"{SAMPLE_RATE:,} samples/s, {FRAME_SECONDS * 1000:.0f} ms per frame")
    print(f"Pitch gate: {GATE_DB} dBFS RMS")
    print(f"{'Signal':<17} {'Peak (dBFS)':>12} {'RMS (dBFS)':>12} {'Pitch (Hz)':>11}")
    for name, samples in signals.items():
        rms, peak, pitch = measure(samples, SAMPLE_RATE)
        pitch_text = "n/a" if pitch is None else f"{pitch:.1f}"
        print(f"{name:<17} {peak:>12.1f} {rms:>12.1f} {pitch_text:>11}")
    print("\nThe steady tone and impulse have the same peak. Compare their RMS levels.")
    print("The quiet tone has the same frequency as the steady tone but falls below the pitch gate.")


if __name__ == "__main__":
    main()
