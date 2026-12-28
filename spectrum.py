"""Windowed Fourier magnitudes and a rolling mel filter-bank history."""

import math

import numpy as np


MAX_FREQUENCY = 8000
MIN_DB = -90
HISTORY_SECONDS = 6
HOP_SECONDS = 0.02
BUFFER_SECONDS = 0.16
MEL_BANDS = 64
HISTORY_COLUMNS = round(HISTORY_SECONDS / HOP_SECONDS)


def hz_to_mel(frequency):
    return 2595 * np.log10(1 + np.asarray(frequency) / 700)


def mel_to_hz(mel):
    return 700 * (10 ** (np.asarray(mel) / 2595) - 1)


def db_level(values, factor):
    return factor * np.log10(np.maximum(values, 10 ** (MIN_DB / factor)))


class Spectrum:
    def __init__(self, sample_rate, frequency_limit):
        self.sample_rate = sample_rate
        self.frequency_limit = frequency_limit
        self.size = 2 ** int(math.log2(sample_rate * 0.064))
        self.hop = max(1, round(sample_rate * HOP_SECONDS))
        self.window = np.hanning(self.size)
        self.magnitude_scale = 2 / self.window.sum()
        self.power_scale = 1 / (self.size * np.dot(self.window, self.window))
        bins = np.fft.rfftfreq(self.size, 1 / sample_rate)
        self.frequencies = bins[bins <= frequency_limit]
        edges = mel_to_hz(np.linspace(0, hz_to_mel(frequency_limit), MEL_BANDS + 2))
        left = (bins - edges[:-2, None]) / np.diff(edges)[:-1, None]
        right = (edges[2:, None] - bins) / np.diff(edges)[1:, None]
        self.filters = np.maximum(0, np.minimum(left, right))
        self.magnitude = None
        self.history = np.full((MEL_BANDS, HISTORY_COLUMNS), MIN_DB)
        self.latest = 0

    def update(self, samples, frames):
        latest = frames // self.hop
        if latest <= self.latest:
            return
        offset = frames - len(samples)
        earliest = (offset + self.size + self.hop - 1) // self.hop
        begin = max(self.latest + 1, earliest, latest - HISTORY_COLUMNS + 1)
        if begin > latest:
            return
        skipped = begin - self.latest - 1
        if skipped >= HISTORY_COLUMNS:
            self.history.fill(MIN_DB)
        elif skipped:
            self.history[:, np.arange(self.latest + 1, begin) % HISTORY_COLUMNS] = MIN_DB

        indices = np.arange(begin, latest + 1)
        starts = indices * self.hop - offset - self.size
        slices = samples[starts[:, None] + np.arange(self.size)]
        magnitude = self.transform(slices)
        self.magnitude = self.magnitude_db(magnitude[-1])
        self.history[:, indices % HISTORY_COLUMNS] = self.mel_db(magnitude)
        self.latest = latest

    def transform(self, frames):
        return np.abs(np.fft.rfft(frames * self.window, axis=-1))

    def magnitude_db(self, magnitude):
        display = magnitude * self.magnitude_scale
        display[[0, -1]] *= 0.5  # DC and Nyquist have no negative-frequency partner.
        return db_level(display[:len(self.frequencies)], 20)

    def mel_db(self, magnitude):
        power = magnitude ** 2 * self.power_scale
        power[:, 1:-1] *= 2
        mel_power = np.einsum("bf,mf->mb", power, self.filters)
        return db_level(mel_power, 10)

    def mel_history(self):
        order = np.arange(self.latest - HISTORY_COLUMNS + 1, self.latest + 1) % HISTORY_COLUMNS
        return self.history[:, order]
