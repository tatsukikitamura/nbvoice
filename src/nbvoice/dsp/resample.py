"""Polyphase resampling (used only for data preparation and for running Hush)."""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy import signal


def resample(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    if fs_in == fs_out:
        return x.astype(np.float32)
    g = gcd(fs_in, fs_out)
    return signal.resample_poly(x, fs_out // g, fs_in // g).astype(np.float32)
