"""Random packet loss with simple concealment.

Loss pattern: Gilbert-Elliott two-state model parameterised by the target loss
rate and the mean burst length (in packets). burst=1 gives independent losses.

Concealment modes:
    zero    - lost packets are silent
    repeat  - repeat the last received packet, attenuated for consecutive losses
    pitch   - repeat the last pitch period of the history (rough idea of
              G.711 Appendix I, written from scratch, not the ITU code)
"""

from __future__ import annotations

import numpy as np


def gilbert_elliott_mask(n_packets: int, loss_rate: float, mean_burst: float, rng: np.random.Generator) -> np.ndarray:
    """Return bool array, True = packet lost."""
    if loss_rate <= 0 or n_packets == 0:
        return np.zeros(n_packets, bool)
    loss_rate = min(loss_rate, 0.95)
    mean_burst = max(mean_burst, 1.0)
    p_bg = 1.0 / mean_burst  # bad -> good
    p_gb = loss_rate * p_bg / (1.0 - loss_rate)  # good -> bad, stationary loss = loss_rate
    p_gb = min(p_gb, 1.0)
    lost = np.zeros(n_packets, bool)
    state = rng.random() < loss_rate
    for i in range(n_packets):
        lost[i] = state
        if state:
            state = rng.random() >= p_bg
        else:
            state = rng.random() < p_gb
    return lost


def _pitch_period(hist: np.ndarray, fs: int, fmin: float = 70.0, fmax: float = 400.0) -> int:
    lo, hi = int(fs / fmax), int(fs / fmin)
    win = hi  # correlation window
    max_lag = min(hi, len(hist) - win)
    if max_lag < lo:
        return lo
    best, best_lag = -np.inf, lo
    tail = hist[-win:]
    for lag in range(lo, max_lag + 1):
        ref = hist[len(hist) - win - lag : len(hist) - lag]
        c = float(np.dot(tail, ref)) / (np.linalg.norm(tail) * np.linalg.norm(ref) + 1e-9)
        if c > best:
            best, best_lag = c, lag
    return best_lag


def apply_packet_loss(
    x: np.ndarray,
    fs: int,
    loss_rate: float,
    packet_ms: float = 20.0,
    mean_burst: float = 1.5,
    plc: str = "repeat",
    rng: np.random.Generator | None = None,
    lost: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (degraded signal, per-packet loss mask)."""
    rng = rng or np.random.default_rng()
    n = int(fs * packet_ms / 1000)
    n_pk = -(-len(x) // n)
    if lost is None:
        lost = gilbert_elliott_mask(n_pk, loss_rate, mean_burst, rng)
    y = x.astype(np.float32).copy()
    run = 0
    for i in range(n_pk):
        s, e = i * n, min((i + 1) * n, len(x))
        if not lost[i]:
            run = 0
            continue
        run += 1
        if plc == "zero" or s == 0:
            y[s:e] = 0.0
        elif plc == "repeat":
            prev = y[max(0, s - n) : s]
            gain = 0.5 ** (run - 1)
            rep = np.resize(prev, e - s) * gain
            y[s:e] = rep
        elif plc == "pitch":
            hist = y[max(0, s - int(fs * 0.06)) : s]
            p = _pitch_period(hist, fs)
            period = hist[-p:] if len(hist) >= p else hist
            gain = max(0.0, 1.0 - 0.2 * (run - 1) * packet_ms / 10.0)
            y[s:e] = np.resize(period, e - s) * gain
        else:
            raise ValueError(f"unknown plc mode {plc}")
    return y, lost
