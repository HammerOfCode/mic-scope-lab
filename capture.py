"""PortAudio capture with one bounded buffer per recording endpoint."""

from dataclasses import dataclass
import threading

import numpy as np
import sounddevice as sd


@dataclass(frozen=True)
class InputDevice:
    index: int
    name: str
    sample_rate: float
    channels: int


def input_devices():
    hosts = sd.query_hostapis()
    devices = sd.query_devices()
    # Windows exposes the same physical input through several APIs.
    preferred = ("Windows WASAPI", "Windows DirectSound", "MME")
    order = sorted(
        range(len(hosts)),
        key=lambda index: preferred.index(hosts[index]["name"])
        if hosts[index]["name"] in preferred else len(preferred),
    )
    for index in order:
        host = hosts[index]
        inputs = [
            InputDevice(
                device_id,
                devices[device_id]["name"],
                devices[device_id]["default_samplerate"],
                devices[device_id]["max_input_channels"],
            )
            for device_id in host["devices"]
            if devices[device_id]["max_input_channels"] > 0
        ]
        if inputs:
            inputs.sort(key=lambda item: item.index != host["default_input_device"])
            return host["name"], inputs
    return "", []


class InputCapture:
    def __init__(self, device, history_seconds=0.08):
        self.sample_rate = device.sample_rate
        self.buffer = np.zeros((round(self.sample_rate * history_seconds), device.channels), dtype=np.float32)
        self.position = 0
        self.lock = threading.Lock()
        self.frames = 0
        self.overflows = 0
        self.stream = sd.InputStream(
            device=device.index,
            samplerate=self.sample_rate,
            channels=device.channels,
            dtype="float32",
            latency="low",
            callback=self.receive,
        )

    def receive(self, indata, frames, _time, status):
        count = min(frames, len(self.buffer))
        if not count:
            return
        with self.lock:
            newest = indata[-count:]
            split = min(count, len(self.buffer) - self.position)
            self.buffer[self.position:self.position + split] = newest[:split]
            self.buffer[:count - split] = newest[split:]
            self.position = (self.position + count) % len(self.buffer)
            self.frames += frames
            self.overflows += int(status.input_overflow)

    def snapshot(self, seconds):
        with self.lock:
            count = min(self.frames, len(self.buffer), round(self.sample_rate * seconds))
            if not count:
                return None
            start = self.position - count
            if start >= 0:
                samples = self.buffer[start:self.position].copy()
            else:
                samples = np.concatenate((self.buffer[start:], self.buffer[:self.position]), axis=0)
            return samples, self.frames, self.overflows

    def close(self):
        try:
            self.stream.abort()
        finally:
            self.stream.close()
