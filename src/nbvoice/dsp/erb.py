"""Band compression: low bins kept linear, high bins merged into ERB bands.

`analysis` (bins -> bands) is a weighted average with triangular weights;
`synthesis` (bands -> bins) interpolates a band-domain gain back to bins.
The first and last band have flat outer edges so every bin is covered.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def hz_to_erb(f):
    return 21.4 * np.log10(1 + 0.00437 * np.asarray(f, dtype=np.float64))


def erb_to_hz(e):
    return (10 ** (np.asarray(e, dtype=np.float64) / 21.4) - 1) / 0.00437


def erb_weights(n_bins: int, fs: int, n_linear: int, n_erb: int) -> np.ndarray:
    """Return W (n_erb, n_bins - n_linear), non-negative triangular weights."""
    freqs = np.linspace(0, fs / 2, n_bins)[n_linear:]
    e_lo, e_hi = hz_to_erb(freqs[0]), hz_to_erb(freqs[-1])
    centers = erb_to_hz(np.linspace(e_lo, e_hi, n_erb))
    w = np.zeros((n_erb, len(freqs)))
    for b in range(n_erb):
        c = centers[b]
        left = centers[b - 1] if b > 0 else None
        right = centers[b + 1] if b < n_erb - 1 else None
        for k, f in enumerate(freqs):
            if f <= c:
                w[b, k] = 1.0 if left is None else max(0.0, (f - left) / (c - left))
            else:
                w[b, k] = 1.0 if right is None else max(0.0, (right - f) / (right - c))
    return w


class BandCompressor(nn.Module):
    def __init__(self, n_bins: int = 81, fs: int = 8000, n_linear: int = 32, n_erb: int = 16):
        super().__init__()
        self.n_bins, self.n_linear, self.n_erb = n_bins, n_linear, n_erb
        self.enabled = n_erb > 0
        if self.enabled:
            w = erb_weights(n_bins, fs, n_linear, n_erb)
            ana = w / w.sum(axis=1, keepdims=True)  # each band = weighted mean of bins
            syn = (w / w.sum(axis=0, keepdims=True)).T  # each bin = weighted mean of bands
            self.register_buffer("ana", torch.tensor(ana.T, dtype=torch.float32), persistent=False)  # (F_hi, E)
            self.register_buffer("syn", torch.tensor(syn.T, dtype=torch.float32), persistent=False)  # (E, F_hi)

    @property
    def n_out(self) -> int:
        return self.n_linear + self.n_erb if self.enabled else self.n_bins

    def analysis(self, x: torch.Tensor) -> torch.Tensor:
        """x (..., F) -> (..., n_out)"""
        if not self.enabled:
            return x
        return torch.cat([x[..., : self.n_linear], x[..., self.n_linear :] @ self.ana], dim=-1)

    def synthesis(self, x: torch.Tensor) -> torch.Tensor:
        """x (..., n_out) -> (..., F)"""
        if not self.enabled:
            return x
        return torch.cat([x[..., : self.n_linear], x[..., self.n_linear :] @ self.syn], dim=-1)
