"""Level and fundamental-frequency measurements for the scope."""

import math

import numpy as np


MIN_PITCH = 60
MAX_PITCH = 1000
GATE_DB = -55


def decibels(amplitude):
    return 20 * math.log10(amplitude) if amplitude > 0 else -math.inf


def measure(samples, sample_rate):
    rms = decibels(float(np.sqrt(np.mean(samples * samples))))
    peak = decibels(float(np.max(np.abs(samples))))
    pitch = detect_pitch(samples, sample_rate) if rms >= GATE_DB else None
    return rms, peak, pitch


def detect_pitch(samples, sample_rate):
    stride = max(1, int(sample_rate // 12_000))
    analysis_rate = sample_rate / stride
    max_lag = math.ceil(analysis_rate / MIN_PITCH)
    usable = len(samples) // stride * stride
    signal = samples[:usable].reshape(-1, stride).mean(axis=1)
    length = len(signal) - max_lag - 1
    if length < 2 * max_lag:
        return None

    signal -= signal.mean()
    # Use a fixed-length window so later lags have the same amount of data.
    reference = signal[:length]
    correlations = np.correlate(signal, reference, mode="valid")
    squares = np.concatenate(([0.0], np.cumsum(signal * signal, dtype=np.float64)))
    energies = squares[length:] - squares[:max_lag + 2] + squares[length]
    scores = np.divide(2 * correlations, energies, out=np.zeros_like(energies), where=energies > 0)

    middle = scores[2:-1]
    peaks = np.flatnonzero((middle > scores[1:-2]) & (middle >= scores[3:])) + 2
    if not len(peaks):
        return None

    # Choose the first strong peak to avoid reading a multiple of its period.
    threshold = max(0.72, 0.92 * float(scores[peaks].max()))
    strong = peaks[scores[peaks] >= threshold]
    if not len(strong):
        return None
    lag = strong[0]
    left, center, right = scores[lag - 1:lag + 2]
    offset = (left - right) / (2 * (left - 2 * center + right))
    frequency = float(analysis_rate / (lag + offset))
    if MIN_PITCH - 0.5 <= frequency <= MAX_PITCH + 0.5:
        return min(MAX_PITCH, max(MIN_PITCH, frequency))
    return None
