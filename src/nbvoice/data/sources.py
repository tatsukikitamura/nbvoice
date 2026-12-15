"""File-based sources driven by JSONL manifests.

Manifest line: {"path": "...", "speaker": "...", "duration": 12.3, "sr": 16000}
(`speaker` is required for speech, ignored for noise / RIR).
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import soundfile as sf

from ..dsp.resample import resample


def read_manifest(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_crop(item, n_out, fs, rng):
    sr = int(item.get("sr") or sf.info(item["path"]).samplerate)
    n_src = int(np.ceil(n_out * sr / fs))
    total = int(item["duration"] * sr) if "duration" in item else sf.info(item["path"]).frames
    start = int(rng.integers(0, max(1, total - n_src)))
    x, sr = sf.read(item["path"], start=start, frames=n_src, dtype="float32", always_2d=True)
    x = x[:, 0]
    return resample(x, sr, fs)


class FileSpeechSource:
    def __init__(self, manifest, fs: int):
        self.fs = fs
        self.items = read_manifest(manifest)
        self.by_spk = defaultdict(list)
        for it in self.items:
            self.by_spk[str(it["speaker"])].append(it)
        self.speakers = sorted(self.by_spk)

    def sample(self, rng, n, exclude=None):
        while True:
            spk = self.speakers[rng.integers(len(self.speakers))]
            if spk != exclude or len(self.speakers) == 1:
                break
        out = np.zeros(0, np.float32)
        utts = self.by_spk[spk]
        while len(out) < n:
            x = _load_crop(utts[rng.integers(len(utts))], n - len(out), self.fs, rng)
            out = np.concatenate([out, x])
        return out[:n], spk


class FileNoiseSource:
    def __init__(self, manifest, fs: int):
        self.fs = fs
        self.items = read_manifest(manifest)

    def sample(self, rng, n):
        out = np.zeros(0, np.float32)
        while len(out) < n:
            out = np.concatenate([out, _load_crop(self.items[rng.integers(len(self.items))], n - len(out), self.fs, rng)])
        return out[:n]


class FileRIRSource:
    def __init__(self, manifest, fs: int, max_seconds: float = 1.0):
        self.fs = fs
        self.items = read_manifest(manifest)
        self.max_n = int(max_seconds * fs)

    def sample(self, rng, kind="near"):
        it = self.items[rng.integers(len(self.items))]
        x, sr = sf.read(it["path"], dtype="float32", always_2d=True)
        x = resample(x[:, rng.integers(x.shape[1])], sr, self.fs)
        peak = int(np.argmax(np.abs(x)))
        x = x[peak : peak + self.max_n]
        return x / (np.abs(x[0]) + 1e-9)
