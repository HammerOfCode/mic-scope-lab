"""Run Mic Scope's FFT and mel analyzer on a two-second signal."""

import numpy as np

from spectrum import MAX_FREQUENCY, MEL_BANDS, Spectrum, hz_to_mel, mel_to_hz


SAMPLE_RATE = 48_000
FREQUENCIES = (500, 2_000)


def main():
    analyzer = Spectrum(SAMPLE_RATE, MAX_FREQUENCY)
    time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    samples = np.concatenate([0.25 * np.sin(2 * np.pi * hz * time) for hz in FREQUENCIES])
    mel_edges = np.linspace(0, hz_to_mel(MAX_FREQUENCY), MEL_BANDS + 2)
    band_centers = mel_to_hz(mel_edges[1:-1])

    print(f"FFT frame: {analyzer.size} samples, {SAMPLE_RATE / analyzer.size:.2f} Hz per bin")
    print(f"Mel bands: {MEL_BANDS}, evenly spaced in mel")
    print(f"{'Time (s)':>8} {'Tone (Hz)':>10} {'FFT peak (Hz)':>14} {'Mel center (Hz)':>16}")
    for end in range(analyzer.hop, len(samples) + 1, analyzer.hop):
        # Supply the latest window and its sample index, as the live app does.
        analyzer.update(samples[max(0, end - analyzer.size):end], end)
        if end not in (SAMPLE_RATE // 2, 3 * SAMPLE_RATE // 2):
            continue
        frequency = FREQUENCIES[(end - 1) // SAMPLE_RATE]
        fft_peak = analyzer.frequencies[np.argmax(analyzer.magnitude)]
        mel_peak = band_centers[np.argmax(analyzer.mel_history()[:, -1])]
        print(f"{end / SAMPLE_RATE:>8.2f} {frequency:>10} {fft_peak:>14.1f} {mel_peak:>16.1f}")

    print("\nThe FFT reports a bin frequency. The mel analyzer reports energy in a wider band.")


if __name__ == "__main__":
    main()
