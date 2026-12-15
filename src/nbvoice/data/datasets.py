"""Torch datasets and builders from YAML config."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .mixer import MixConfig, Mixer
from .sources import FileNoiseSource, FileRIRSource, FileSpeechSource
from .synthetic import SyntheticNoiseSource, SyntheticRIRSource, SyntheticSpeechSource


class MixDataset(Dataset):
    """`fixed=True`: item i is always the same mixture (validation).
    `fixed=False`: every access draws a new mixture (training)."""

    def __init__(self, mixer: Mixer, n_items: int, seed: int = 0, fixed: bool = False):
        self.mixer, self.n_items, self.seed, self.fixed = mixer, n_items, seed, fixed
        self._calls = 0

    def __len__(self):
        return self.n_items

    def __getitem__(self, i):
        if self.fixed:
            rng = np.random.default_rng([self.seed, i])
        else:
            info = torch.utils.data.get_worker_info()
            wid = info.id if info is not None else 0
            self._calls += 1
            rng = np.random.default_rng([self.seed, wid, self._calls, int(torch.initial_seed() % 2**31)])
        d = self.mixer(rng)
        return {k: torch.from_numpy(d[k]) for k in ("noisy", "clean", "interferer", "noise")}


def build_sources(src_cfg: dict, fs_src: int, split: str):
    """src_cfg example (synthetic):
        {type: synthetic, n_speakers: 40, seed: 1}
    file-based:
        {type: files, speech: m.jsonl, interferer: m2.jsonl, noise: n.jsonl, rir: r.jsonl | synthetic}
    For file-based configs every path may contain `{split}`.
    """
    if src_cfg["type"] == "synthetic":
        base = int(src_cfg.get("seed", 0)) + {"train": 0, "val": 100, "test": 200}[split]
        speech = SyntheticSpeechSource(src_cfg.get("n_speakers", 40), fs_src, base)
        interf = SyntheticSpeechSource(src_cfg.get("n_speakers", 40), fs_src, base + 50)  # disjoint speakers
        noise = SyntheticNoiseSource(fs_src, base)
        rir = SyntheticRIRSource(fs_src)
        return speech, interf, noise, rir
    fmt = lambda p: p.format(split=split)  # noqa: E731
    speech = FileSpeechSource(fmt(src_cfg["speech"]), fs_src)
    interf = FileSpeechSource(fmt(src_cfg["interferer"]), fs_src)
    noise = FileNoiseSource(fmt(src_cfg["noise"]), fs_src)
    r = src_cfg.get("rir", "synthetic")
    rir = None if r is None else (SyntheticRIRSource(fs_src) if r == "synthetic" else FileRIRSource(fmt(r), fs_src))
    return speech, interf, noise, rir


def build_mixer(data_cfg: dict, split: str, force: dict | None = None) -> Mixer:
    mix_kwargs = {k: (tuple(v) if isinstance(v, list) else v) for k, v in data_cfg.get("mix", {}).items()}
    cfg = MixConfig(**mix_kwargs)
    if force:
        cfg.force = dict(force)
    return Mixer(cfg, *build_sources(data_cfg["sources"], cfg.fs_src, split))
