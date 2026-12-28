# Learn audio with Mic Scope

Start with your own voice. Hum a steady note, then say a sustained vowel, clap once, and pause. Watch the same microphone signal in **Waveforms and pitch** and **Fourier spectrum and mel**. These views answer different questions about the same samples.

## Which view should I use?

| View or control | What it tells you | When to use it |
|---|---|---|
| **Waveform** | The signed sample amplitude over the latest 10, 20, or 40 ms. | Find transients, see periodic cycles, and look for clipping. **Vertical zoom** changes the display scale for both mics. |
| **RMS and peak** | RMS describes the typical signal level in the analysis frame. Peak is the largest absolute sample in that frame. | Compare sustained levels and check how close transients are to full scale. Changing vertical zoom leaves these measurements intact. |
| **Pitch and pitch history** | An estimate of the fundamental frequency now and over the last ten seconds. Gaps represent frames without a pitch estimate. | Track a single voice or recurring tone. Hum steadily, then slide upward and watch the trace follow. |
| **Pitch coverage** | The share of analyzed frames above −55 dBFS RMS with a pitch estimate, accumulated since capture started. | Compare detection coverage under similar conditions. Use a known reference to measure pitch accuracy. |
| **Fourier spectrum** | The strength of individual frequency bins in the latest analysis frame. | Find a steady tone, hum, or harmonic and read its frequency in hertz. |
| **Mel spectrogram** | A six-second history of energy in 64 frequency bands, with more detail in the lower frequencies. | Follow a pitch glide, see bursts of sound, or compare how a vowel and a consonant distribute energy over time. |
| **Sound events** | YAMNet estimates for crying, coughing, shouting, alarms, and sirens. | Explore whether the model recognizes a sound and how the estimates vary with distance or background noise. |
| **Add microphone** | A second view with matching time, amplitude, frequency, and color scales. | Compare microphone response, positioning, or gain on the same source. |

## Waveform, level, and pitch

Let $x[n]$ be the samples in a frame of $N$ samples. A peak magnitude of 1 represents digital full scale.

```math
\begin{aligned}
A_{\mathrm{peak}} &= \max_n |x[n]|, \\
A_{\mathrm{RMS}} &= \sqrt{\frac{1}{N}\sum_{n=0}^{N-1}x[n]^2}, \\
L_{\mathrm{dBFS}} &= 20\log_{10}(A).
\end{aligned}
```

A sine wave with peak amplitude 0.25 has a peak of about **−12.0 dBFS** and an RMS level of about **−15.1 dBFS**. A brief impulse can have the same peak with a much lower RMS. dBFS is relative to the digital full-scale limit. Measuring acoustic sound pressure in dB SPL requires a calibrated setup.

Pitch uses repetition in the waveform. After averaging groups of samples and subtracting the mean, the pitch detector scores how closely a reference section matches a copy delayed by $\ell$ samples. [Pitch implementation](../audio_analysis.py)

```math
S(\ell) =
\frac{2\sum_{n=0}^{L-1} s[n]s[n+\ell]}
     {\sum_{n=0}^{L-1} s[n]^2 + \sum_{n=0}^{L-1} s[n+\ell]^2},
\qquad f_0 \approx \frac{f_a}{\ell}.
```

Here $L$ is the comparison length and $f_a$ is the sample rate after averaging. The detector picks an early strong score peak, refines the lag between samples, and accepts pitch estimates from **60 to 1,000 Hz**. Broadband noise and unvoiced speech often give gaps. A single musical or vocal note can have harmonics that are stronger than its fundamental, so the tallest FFT peak can differ from the pitch estimate.

## How the FFT is calculated

An FFT is a fast way to compute the discrete Fourier transform (DFT). For each short frame, Mic Scope multiplies the samples by a Hann window $w[n]$, which tapers the ends and reduces leakage into nearby bins.

```math
w[n] = \tfrac{1}{2}\left(1-\cos\frac{2\pi n}{N-1}\right),
\qquad
X[k] = \sum_{n=0}^{N-1} x[n]w[n]e^{-i 2\pi kn/N},
\qquad
f_k = \frac{k f_s}{N}.
```

$f_s$ is the sample rate, $n$ indexes time samples, and $k$ indexes frequency bins. A direct DFT evaluates the full sum for every bin. An FFT reuses intermediate results. For power-of-two sizes, a radix-2 FFT can split the sequence into even and odd samples, transform each half, and combine them with phase factors. This reduces the operation count from $O(N^2)$ to $O(N\log N)$.

Mic Scope uses NumPy's real FFT and displays the one-sided magnitude. It divides by the sum of the window coefficients and doubles interior bins to account for the matching negative-frequency components. DC and Nyquist are exceptions to the doubling. It converts the resulting amplitude $A$ to dBFS with $20\log_{10}(A)$. The underlying $X[k]$ is complex and contains phase. [Spectrum implementation](../spectrum.py)

At **48 kHz**, Mic Scope uses **2,048 samples**, about **42.7 ms** per frame. Bin spacing is **23.44 Hz**, so the peak in the plot reports the nearest strong bin. The app updates the analysis on a **20 ms hop**, so those frames overlap.

## How the mel spectrogram is calculated

A mel spectrogram starts with repeated FFTs. Each frame contributes a column, and its FFT bins are grouped into bands spaced on the mel scale. Mic Scope uses the following conversion between hertz and mel.

```math
m(f) = 2595\log_{10}\left(1+\frac{f}{700}\right),
\qquad
f(m) = 700\left(10^{m/2595}-1\right).
```

Mic Scope spaces the filter edges evenly in mel, converts them back to hertz, and uses triangular filters $H_b[k]$ that weight nearby FFT bins. For frame $t$, the app computes one-sided bin power $P_t[k]$, adds the weighted power in band $b$, and converts that band to decibels.

```math
P_t[k] = \frac{c_k|X_t[k]|^2}
                 {N\sum_{n=0}^{N-1} w[n]^2},
\qquad
E_t[b] = \sum_k H_b[k]P_t[k],
\qquad
L_t[b] = 10\log_{10}(E_t[b]).
```

Here $c_k=2$ for interior bins and $c_k=1$ for DC and Nyquist. A band with lower edge $f_L$, center $f_C$, and upper edge $f_R$ uses the following weight at bin frequency $f_k$.

```math
H_b[k] = \max\!\left(0,\,\min\!\left(
  \frac{f_k-f_L}{f_C-f_L},
  \frac{f_R-f_k}{f_R-f_C}
\right)\right).
```

The weight is 1 at the center and 0 at the edges. Higher bands span more hertz. The display maps lower power to purple and higher power to orange and yellow on a shared **−85 to −25 dBFS** color range. In two-microphone mode, the frequency limit is the smaller of **8 kHz** and the inputs' Nyquist frequencies.

**Use the FFT** when you want to read a frequency or distinguish nearby harmonics in a particular frame. **Use the mel spectrogram** when you want to follow frequency patterns through time. If you need both timing and narrow frequency detail, a spectrogram with a linear frequency axis retains more of the individual FFT-bin detail. Mel aggregation can put nearby components into the same band.

## Sound events and microphone comparisons

Sound events are a model-based measurement. The app supplies YAMNet with **0.975 seconds** of mono audio resampled to **16 kHz**, and schedules a new analysis about every **0.5 seconds**. It groups related model labels and displays scores of 0.25 or higher. These are model scores for that window. Check them against what you heard, including missed detections during quiet or noisy moments. [Event implementation](../sound_events.py)

For a microphone comparison, place both mics the same distance from your voice and note the input gains and enhancements in Windows. With both connected to one multichannel interface, pick separate channels of the same device. Their samples share one stream. Separately listed devices may show different latencies. If a controller mixes the microphones before the app receives them, the individual signals are already combined.

## Run the learning scripts

From the Mic Scope source directory, use an environment with NumPy installed, such as the build environment created by Mic Scope:

```powershell
python -m examples.levels_and_pitch
python -m examples.fft_and_mel
```

- [Levels and pitch](../examples/levels_and_pitch.py) uses the same peak, RMS, and pitch functions as the app. Compare a 250 Hz tone with a single impulse at the same peak, then see what happens when the tone falls below the pitch gate.
- [FFT and mel](../examples/fft_and_mel.py) feeds a 500 Hz test tone followed by a 2,000 Hz test tone into the app's spectrum analyzer. Compare the peak FFT bin and the center of the strongest mel band. Change `FREQUENCIES` to try two values that are closer together.

Both scripts use generated test signals and print their measurements. The experiments use no microphone, playback, or audio files.
