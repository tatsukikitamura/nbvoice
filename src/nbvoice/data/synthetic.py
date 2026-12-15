"""Synthetic sources for smoke tests (no downloads needed).

Pseudo-speech: glottal-like pulse train shaped by formant resonators, split into
syllables with pauses and unvoiced noise bursts. Each "speaker" has its own F0,
formant scale and speaking rate. It is only meant to make the pipeline run
end to end; numbers measured on it say nothing about real speech.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

VOWELS = np.array(
    [[730, 1090, 2440], [270, 2290, 3010], [300, 870, 2240], [530, 1840, 2480], [570, 840, 2410]], dtype=np.float64
)


def _resonator(x, f, bw, fs):
    r = np.exp(-np.pi * bw / fs)
    theta = 2 * np.pi * f / fs
    a = [1.0, -2 * r * np.cos(theta), r * r]
    b = [1 - r]
    return signal.lfilter(b, a, x)


class SyntheticSpeaker:
    def __init__(self, rng: np.random.Generator, spk_id: int):
        self.id = spk_id
        female = rng.random() < 0.5
        self.f0 = rng.uniform(170, 250) if female else rng.uniform(90, 140)
        self.formant_scale = rng.uniform(1.05, 1.18) if female else rng.uniform(0.88, 1.0)
        self.rate = rng.uniform(0.8, 1.25)

    def utterance(self, n: int, fs: int, rng: np.random.Generator) -> np.ndarray:
        out = np.zeros(n)
        pos = int(rng.uniform(0, 0.2) * fs)
        while pos < n:
            if rng.random() < 0.15:  # pause
                pos += int(rng.uniform(0.05, 0.35) * fs)
                continue
            if rng.random() < 0.4:  # unvoiced burst
                m = int(rng.uniform(0.03, 0.09) * fs / self.rate)
                burst = signal.lfilter([1, -0.95], [1], rng.standard_normal(m)) * 0.05
                burst *= np.hanning(m)
                e = min(n, pos + m)
                out[pos:e] += burst[: e - pos]
                pos += m
                if pos >= n:
                    break
            m = int(rng.uniform(0.10, 0.28) * fs / self.rate)
            t = np.arange(m) / fs
            f0 = self.f0 * (1 + 0.08 * np.sin(2 * np.pi * rng.uniform(1, 4) * t + rng.uniform(0, 6)) + rng.uniform(-0.1, 0.1))
            phase = np.cumsum(f0 / fs)
            src = signal.sawtooth(2 * np.pi * phase) + 0.02 * rng.standard_normal(m)
            v = VOWELS[rng.integers(len(VOWELS))] * self.formant_scale
            seg = sum(g * _resonator(src, f, bw, fs) for f, bw, g in zip(v, (80, 100, 140), (1.0, 0.6, 0.3)) if f < fs / 2 - 200)
            seg = seg * np.hanning(m) ** 0.5 * rng.uniform(0.5, 1.0)
            e = min(n, pos + m)
            out[pos:e] += seg[: e - pos]
            pos += m
        peak = np.max(np.abs(out)) + 1e-9
        return (out / peak * 0.5).astype(np.float32)


class SyntheticSpeechSource:
    def __init__(self, n_speakers: int, fs: int, seed: int):
        rng = np.random.default_rng(seed)
        self.fs = fs
        self.speakers = [SyntheticSpeaker(rng, seed * 10000 + i) for i in range(n_speakers)]

    def sample(self, rng, n, exclude=None):
        while True:
            spk = self.speakers[rng.integers(len(self.speakers))]
            if spk.id != exclude or len(self.speakers) == 1:
                return spk.utterance(n, self.fs, rng), spk.id


class SyntheticNoiseSource:
    KINDS = ("white", "pink", "brown", "hum", "babble", "fan")

    def __init__(self, fs: int, seed: int = 0):
        self.fs = fs
        self._babble_spk = SyntheticSpeechSource(8, fs, seed + 777)

    def sample(self, rng, n):
        kind = self.KINDS[rng.integers(len(self.KINDS))]
        fs = self.fs
        if kind == "white":
            x = rng.standard_normal(n)
        elif kind in ("pink", "brown"):
            spec = np.fft.rfft(rng.standard_normal(n))
            f = np.maximum(np.fft.rfftfreq(n, 1 / fs), 20.0)
            spec /= np.sqrt(f) if kind == "pink" else f
            x = np.fft.irfft(spec, n)
        elif kind == "hum":
            t = np.arange(n) / fs
            base = 50.0 if rng.random() < 0.5 else 60.0
            x = sum(rng.uniform(0.2, 1) / k * np.sin(2 * np.pi * base * k * t + rng.uniform(0, 6)) for k in range(1, 12))
            x += 0.05 * rng.standard_normal(n)
        elif kind == "babble":
            x = sum(self._babble_spk.sample(rng, n)[0] for _ in range(rng.integers(4, 8)))
        else:  # fan: amplitude-modulated low-passed noise
            t = np.arange(n) / fs
            x = signal.lfilter([1], [1, -0.9], rng.standard_normal(n))
            x *= 1 + 0.3 * np.sin(2 * np.pi * rng.uniform(5, 30) * t)
        x = np.asarray(x, dtype=np.float64)
        return (x / (np.std(x) + 1e-9) * 0.1).astype(np.float32)


class SyntheticRIRSource:
    """Exponentially decaying noise tail after a direct-path impulse.
    'near': short RT60 and strong direct path; 'far': long RT60, weak direct path."""

    def __init__(self, fs: int):
        self.fs = fs

    def sample(self, rng, kind="near"):
        fs = self.fs
        rt60 = rng.uniform(0.1, 0.3) if kind == "near" else rng.uniform(0.3, 0.8)
        drr_db = rng.uniform(6, 15) if kind == "near" else rng.uniform(-6, 3)
        n = int(rt60 * fs * 1.2)
        t = np.arange(n) / fs
        tail = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
        tail[: int(0.002 * fs)] = 0
        direct_e = 1.0
        tail *= np.sqrt(direct_e / (np.sum(tail**2) + 1e-12) * 10 ** (-drr_db / 10))
        tail[0] += 1.0
        return tail.astype(np.float32)
