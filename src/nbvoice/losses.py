"""Training losses.

total = w_spec * multi-resolution power-compressed spectral loss
      + w_sisdr * (-SI-SDR / 10)
      + w_aux * L1(background-speaker band mask)        (training-only head)

The spectral term follows the hybrid loss used by GTCRN (compressed complex
+ compressed magnitude MSE). It is level-sensitive, which matters here because
"louder talker = main talker"; SI-SDR alone is scale-invariant.

With power compression p = 0.3 the spectral term scales as level^0.6, so an item
at -35 dBFS weighs about 1/4 of one at -15 dBFS. `spec_level_dbfs` removes that:
estimate and target are scaled by the same gain, which brings the target to this
RMS level. A wrong output gain is still penalised; only the item weights change.
"""

from __future__ import annotations

import torch

from .dsp.stft import stft


def si_sdr(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """(B, N) -> (B,) in dB."""
    est = est - est.mean(-1, keepdim=True)
    ref = ref - ref.mean(-1, keepdim=True)
    alpha = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + eps)
    target = alpha * ref
    noise = est - target
    return 10 * torch.log10(target.pow(2).sum(-1) / (noise.pow(2).sum(-1) + eps) + eps)


def _abs2(z: torch.Tensor) -> torch.Tensor:
    """|z|^2 of a complex tensor. Unlike z.abs(), its gradient is finite at z = 0
    (complex abs backward is z/|z| = 0/0 there, which turned training into NaN)."""
    return torch.view_as_real(z).pow(2).sum(-1)


def _compressed(spec: torch.Tensor, p: float):
    mag = _abs2(spec).clamp_min(1e-16).sqrt()  # == spec.abs().clamp_min(1e-8), NaN-free gradient
    return spec * mag.pow(p - 1), mag.pow(p)


def spectral_loss(est, ref, resolutions=((64, 16), (160, 40), (256, 64)), p: float = 0.3):
    total = 0.0
    for n_fft, hop in resolutions:
        win = torch.hann_window(n_fft, device=est.device)
        e = torch.stft(est, n_fft, hop, window=win, return_complex=True)
        r = torch.stft(ref, n_fft, hop, window=win, return_complex=True)
        ec, em = _compressed(e, p)
        rc, rm = _compressed(r, p)
        total = total + 30 * _abs2(ec - rc).mean() + 70 * (em - rm).pow(2).mean()
    return total / len(resolutions)


def match_level(est, ref, level_dbfs: float, min_rms: float = 1e-4):
    """Scale both signals by the gain that brings `ref` to `level_dbfs` (RMS), per item.
    `min_rms` (-80 dBFS) bounds the gain for (nearly) silent targets."""
    rms = ref.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(min_rms)
    g = 10 ** (level_dbfs / 20) / rms
    return est * g, ref * g


def aux_target(batch: dict, bands, n_fft=160, hop=80) -> torch.Tensor:
    """Ratio of competing-talker magnitude to total, in the band domain. (B, T, F0)"""
    def bm(x):
        return bands.analysis(stft(x, n_fft, hop).abs().transpose(1, 2))

    s, b, n = bm(batch["clean"]), bm(batch["interferer"]), bm(batch["noise"])
    return b / (s + b + n + 1e-8)


class Loss(torch.nn.Module):
    def __init__(self, w_spec=1.0, w_sisdr=1.0, w_aux=0.1, spec_level_dbfs=None):
        super().__init__()
        self.spec_level_dbfs = spec_level_dbfs
        self.w_spec, self.w_sisdr, self.w_aux = w_spec, w_sisdr, w_aux

    def forward(self, est, batch, aux=None, bands=None):
        ref = batch["clean"]
        e, r = (est, ref) if self.spec_level_dbfs is None else match_level(est, ref, self.spec_level_dbfs)
        parts = {"spec": spectral_loss(e, r), "sisdr": -si_sdr(est, ref).mean() / 10}
        total = self.w_spec * parts["spec"] + self.w_sisdr * parts["sisdr"]
        if aux is not None and self.w_aux > 0:
            tgt = aux_target(batch, bands)
            t = min(tgt.shape[1], aux.shape[1])
            parts["aux"] = (aux[:, :t] - tgt[:, :t]).abs().mean()
            total = total + self.w_aux * parts["aux"]
        parts["total"] = total
        return total, {k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in parts.items()}
