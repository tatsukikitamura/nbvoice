"""Telephone band-limiting and level utilities."""

from __future__ import annotations

import numpy as np
from scipy import signal


def telephone_bandpass(x: np.ndarray, fs: int = 8000, low: float = 300.0, high: float = 3400.0, order: int = 4) -> np.ndarray:
    """Causal Butterworth band-pass (applied identically to input and target)."""
    high = min(high, 0.49 * fs)
    sos = signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


def rms(x: np.ndarray, eps: float = 1e-12) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + eps))


def active_rms(x: np.ndarray, fs: int, frame_ms: float = 20.0, thresh_db: float = -40.0) -> float:
    """RMS over frames within `thresh_db` of the loudest frame (simple active level)."""
    n = max(1, int(fs * frame_ms / 1000))
    t = len(x) // n
    if t == 0:
        return rms(x)
    e = np.mean(np.square(x[: t * n].reshape(t, n), dtype=np.float64), axis=1) + 1e-12
    e_db = 10 * np.log10(e)
    act = e[e_db > e_db.max() + thresh_db]
    return float(np.sqrt(act.mean()))


def scale_to_ratio(ref: np.ndarray, other: np.ndarray, ratio_db: float, fs: int) -> np.ndarray:
    """Scale `other` so that 20*log10(active_rms(ref)/active_rms(other)) == ratio_db."""
    r = active_rms(ref, fs)
    o = active_rms(other, fs)
    if o < 1e-9:
        return other
    return other * (r / o) * 10 ** (-ratio_db / 20)
