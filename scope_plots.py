"""Shared rendering for the live and loaded-WAV signal plots."""

import tkinter as tk

import numpy as np

from spectrum import MIN_DB, hz_to_mel


from ui_theme import CHART_GRID, CHART_PLOT, CHART_TEXT
MEL_COLOR_MIN_DB = -85
MEL_COLOR_MAX_DB = -25
MEL_COLOR_STOPS = (
    (12, 9, 31), (50, 16, 90), (102, 28, 128), (153, 45, 128),
    (207, 66, 109), (246, 109, 78), (253, 162, 100), (252, 241, 176),
)
MEL_PALETTE = np.array([
    np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(MEL_COLOR_STOPS)), values)
    for values in zip(*MEL_COLOR_STOPS)
]).T.astype(np.uint8)


def plot_axes(canvas, y_ticks, x_ticks, divisions, *, left=43, bottom=21):
    canvas.delete("all")
    width, height = canvas.winfo_width(), canvas.winfo_height()
    top = 11
    span = max(1, width - left - 13)
    depth = max(1, height - top - bottom)
    canvas.create_rectangle(left, top, left + span, top + depth, fill=CHART_PLOT, outline=CHART_GRID)
    for index in range(divisions + 1):
        x = left + span * index / divisions
        canvas.create_line(x, top, x, top + depth, fill=CHART_GRID)
    for fraction, text in y_ticks:
        y = top + fraction * depth
        canvas.create_line(left, y, left + span, y, fill=CHART_GRID)
        canvas.create_text(left - 6, y, anchor="e", text=text, fill=CHART_TEXT, font=("Segoe UI", 9))
    for fraction, text, anchor in x_ticks:
        canvas.create_text(left + fraction * span, height - 11, anchor=anchor, text=text, fill=CHART_TEXT,
                           font=("Segoe UI", 9))
    return left, top, span, depth


def draw_envelope(canvas, samples, axes, color, zoom=1):
    left, top, span, depth = axes
    columns = min(len(samples), int(span))
    positions = np.linspace(0, len(samples), columns + 1, dtype=int)[:-1]
    maxima = np.maximum.reduceat(samples, positions)
    minima = np.minimum.reduceat(samples, positions)
    maximum_y = top + depth * (1 - np.clip(maxima * zoom, -1, 1)) / 2
    minimum_y = top + depth * (1 - np.clip(minima * zoom, -1, 1)) / 2
    x = left + np.linspace(0, span, columns)
    middle = (minimum_y + maximum_y) / 2
    trace = np.column_stack((x, middle)).ravel().tolist()
    if len(trace) >= 4:
        canvas.create_line(*trace, fill=color)
    for position, low, high in zip(x, minimum_y, maximum_y):
        if low - high > 1:
            canvas.create_line(position, low, position, high, fill=color)


def hz_label(frequency):
    if frequency >= 1000:
        return f"{frequency / 1000:g}k"
    return f"{frequency:g}"


def draw_fft(canvas, spectrum, frequency_limit, color, magnitude=None, dashed=False):
    x_ticks = [(fraction, hz_label(frequency_limit * fraction), anchor)
               for fraction, anchor in ((0, "w"), (0.25, "center"), (0.5, "center"),
                                        (0.75, "center"), (1, "e"))]
    y_ticks = [(level / MIN_DB, f"{level}") for level in (0, -30, -60, MIN_DB)]
    left, top, span, depth = plot_axes(canvas, y_ticks, x_ticks, 4)
    if spectrum is None:
        return
    if magnitude is None:
        magnitude = spectrum.magnitude
    if magnitude is None:
        return
    x = left + span * spectrum.frequencies / frequency_limit
    y = top + depth * np.clip(magnitude / MIN_DB, 0, 1)
    canvas.create_line(*np.column_stack((x, y)).ravel().tolist(), fill=color, width=1.25, dash=(5, 3) if dashed else ())


def mel_ticks(frequency_limit):
    frequency_ticks = [0, *(hz for hz in (500, 1000, 2000, 4000) if hz <= 0.8 * frequency_limit),
                       frequency_limit]
    return [(1 - float(hz_to_mel(hz) / hz_to_mel(frequency_limit)), hz_label(hz))
               for hz in frequency_ticks]


def draw_mel_image(canvas, mel, axes):
    left, top, span, depth = axes
    mel = mel[::-1]  # Put the highest mel band at the top.
    rows = np.arange(depth) * mel.shape[0] // depth
    cols = np.arange(span) * mel.shape[1] // span
    pixels = mel[np.ix_(rows, cols)]
    scale = 255 / (MEL_COLOR_MAX_DB - MEL_COLOR_MIN_DB)
    colors = np.clip((pixels - MEL_COLOR_MIN_DB) * scale, 0, 255).astype(np.uint8)
    ppm = f"P6\n{span} {depth}\n255\n".encode() + MEL_PALETTE[colors].tobytes()
    if not hasattr(canvas, "mel_image"):
        canvas.mel_image = tk.PhotoImage(master=canvas, data=ppm, format="PPM")
    else:
        canvas.mel_image.configure(data=ppm, format="PPM")
    canvas.create_image(left, top, image=canvas.mel_image, anchor="nw")


def draw_mel_key(canvas):
    for x, (red, green, blue) in enumerate(MEL_PALETTE[np.linspace(0, 255, 64, dtype=int)]):
        canvas.create_line(x, 0, x, 10, fill=f"#{red:02x}{green:02x}{blue:02x}")
