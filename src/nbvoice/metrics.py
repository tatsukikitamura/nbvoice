"""Objective metrics at 8 kHz.

PESQ uses the `pesq` package (ITU-T P.862 reference code, narrow-band mode).
That code is under the PESQ IPR notice (no commercial use of the results without
permission from the owners), so it is an optional, evaluation-only dependency
and is never redistributed with this project.
"""

from __future__ import annotations

import math

import numpy as np


def si_sdr(est: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> float:
    est = est.astype(np.float64) - est.mean()
    ref = ref.astype(np.float64) - ref.mean()
    alpha = np.dot(est, ref) / (np.dot(ref, ref) + eps)
    t = alpha * ref
    return float(10 * np.log10((np.dot(t, t) + eps) / (np.dot(est - t, est - t) + eps)))


def pesq_nb(ref: np.ndarray, est: np.ndarray, fs: int = 8000) -> float:
    try:
        from pesq import pesq
    except ImportError:
        return math.nan
    try:
        return float(pesq(fs, ref.astype(np.float32), est.astype(np.float32), "nb"))
    except Exception:  # e.g. NoUtterancesError on silent input
        return math.nan


def stoi(ref: np.ndarray, est: np.ndarray, fs: int = 8000) -> float:
    try:
        from pystoi import stoi as _stoi
    except ImportError:
        return math.nan
    return float(_stoi(ref, est, fs, extended=False))


def all_metrics(ref: np.ndarray, est: np.ndarray, fs: int = 8000) -> dict:
    n = min(len(ref), len(est))
    ref, est = ref[:n], est[:n]
    return {"pesq_nb": pesq_nb(ref, est, fs), "stoi": stoi(ref, est, fs), "si_sdr": si_sdr(est, ref)}
