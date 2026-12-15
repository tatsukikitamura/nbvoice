"""Causal STFT / iSTFT for 8 kHz, 10 ms hop processing.

Framing convention (n_fft=160, hop=80):
    frame t covers input samples [t*hop - (n_fft - hop), t*hop + hop).
    In streaming, call t receives the 80 new samples [t*hop, t*hop+hop) and
    returns 80 output samples that estimate input samples [t*hop - hop, t*hop).

So the streaming output is delayed by exactly `n_fft - hop` = 80 samples, and
with the 10 ms block buffer the algorithmic latency is n_fft = 160 samples
(20 ms). The offline functions below follow the same framing and return
signals aligned with the input (the 80-sample delay removed), which is what
training and offline evaluation use.

The analysis and synthesis windows are both sqrt-Hann (periodic). Their
product is a periodic Hann window, which sums to 1 at 50 % overlap, so
STFT -> iSTFT is a perfect reconstruction.
"""

from __future__ import annotations

import numpy as np
import torch


def sqrt_hann(n_fft: int, dtype=torch.float32) -> torch.Tensor:
    return torch.hann_window(n_fft, periodic=True, dtype=dtype).sqrt()


def sqrt_hann_np(n_fft: int) -> np.ndarray:
    n = np.arange(n_fft)
    return np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * n / n_fft)).astype(np.float32)


def stft(x: torch.Tensor, n_fft: int = 160, hop: int = 80) -> torch.Tensor:
    """x: (B, N) -> complex spec (B, F, T) with T = ceil(N / hop) + 1.

    The extra frame is the streaming "flush" (80 more samples of zeros) needed
    to complete the last 80 aligned output samples."""
    if x.dim() == 1:
        x = x.unsqueeze(0)
    b, n = x.shape
    t = -(-n // hop) + 1
    pad_right = t * hop - n
    x = torch.nn.functional.pad(x, (n_fft - hop, pad_right))
    frames = x.unfold(-1, n_fft, hop)  # (B, T, n_fft)
    win = sqrt_hann(n_fft, x.dtype).to(x.device)
    spec = torch.fft.rfft(frames * win, dim=-1)  # (B, T, F)
    return spec.transpose(1, 2)


def istft(spec: torch.Tensor, n_fft: int = 160, hop: int = 80, length: int | None = None) -> torch.Tensor:
    """complex spec (B, F, T) -> (B, N), aligned with the input of `stft`."""
    b, f, t = spec.shape
    win = sqrt_hann(n_fft, spec.real.dtype).to(spec.device)
    frames = torch.fft.irfft(spec.transpose(1, 2), n=n_fft, dim=-1) * win  # (B, T, n_fft)
    total = (t - 1) * hop + n_fft
    y = torch.nn.functional.fold(
        frames.transpose(1, 2), output_size=(1, total), kernel_size=(1, n_fft), stride=(1, hop)
    ).reshape(b, total)
    y = y[:, n_fft - hop :]
    if length is not None:
        y = y[:, :length]
    return y


class StreamingSTFT:
    """Numpy streaming analysis/synthesis. One call per 10 ms block."""

    def __init__(self, n_fft: int = 160, hop: int = 80):
        assert n_fft == 2 * hop, "50 % overlap expected"
        self.n_fft, self.hop = n_fft, hop
        self.win = sqrt_hann_np(n_fft)
        self.reset()

    def reset(self) -> None:
        self.in_buf = np.zeros(self.n_fft - self.hop, np.float32)
        self.ola_buf = np.zeros(self.n_fft - self.hop, np.float32)

    def analysis(self, block: np.ndarray) -> np.ndarray:
        """block: (hop,) float32 -> complex (F,)"""
        frame = np.concatenate([self.in_buf, block.astype(np.float32)])
        self.in_buf = frame[self.hop :].copy()
        return np.fft.rfft(frame * self.win)

    def synthesis(self, spec: np.ndarray) -> np.ndarray:
        """spec: complex (F,) -> (hop,) float32, delayed by n_fft - hop samples."""
        frame = np.fft.irfft(spec, n=self.n_fft).astype(np.float32) * self.win
        out = self.ola_buf + frame[: self.hop]
        self.ola_buf = frame[self.hop :].copy()
        return out

    @property
    def delay(self) -> int:
        return self.n_fft - self.hop
