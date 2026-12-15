"""GTCRN-8k: causal, streaming-friendly enhancement network for 8 kHz telephone speech.

Input : complex STFT (B, F=81, T, 2) from nbvoice.dsp.stft (n_fft 160, hop 80)
Output: enhanced complex STFT (same shape), via a complex ratio mask (CRM)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from ..dsp.erb import BandCompressor
from ..dsp.stft import istft, stft
from .blocks import DPGRNN, ConvBlock, GTConvBlock, sfe


@dataclass
class ModelConfig:
    fs: int = 8000
    n_fft: int = 160
    hop: int = 80
    n_linear: int = 32  # bins kept linear (0..1550 Hz)
    n_erb: int = 16  # bands for the remaining bins; 0 disables compression
    channels: int = 16
    gt_hidden: int = 16
    dilations: list = field(default_factory=lambda: [1, 2, 5])
    n_dprnn: int = 2
    dp_hidden: int = 16
    dp_groups: int = 2
    compress_power: float = 0.5
    aux_head: bool = True  # background-speaker mask head, used in training only

    @property
    def n_bins(self) -> int:
        return self.n_fft // 2 + 1


def _down(f: int) -> int:  # conv k=5, s=2, p=2
    return (f + 4 - 5) // 2 + 1


class GTCRN8k(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        C = cfg.channels
        self.bands = BandCompressor(cfg.n_bins, cfg.fs, cfg.n_linear, cfg.n_erb)
        f0 = self.bands.n_out
        f1 = _down(f0)
        f2 = _down(f1)
        self.f_sizes = (f0, f1, f2)

        self.enc_conv = nn.ModuleList([ConvBlock(9, C, 5, 2), ConvBlock(C, C, 5, 2, groups=2)])
        self.enc_gt = nn.ModuleList(GTConvBlock(C, cfg.gt_hidden, d) for d in cfg.dilations)
        self.dprnn = nn.ModuleList(DPGRNN(C, f2, cfg.dp_hidden, cfg.dp_groups) for _ in range(cfg.n_dprnn))
        self.dec_gt = nn.ModuleList(GTConvBlock(C, cfg.gt_hidden, d) for d in reversed(cfg.dilations))
        self.dec_conv = nn.ModuleList(
            [
                ConvBlock(C, C, 5, 2, groups=2, deconv=True, out_pad=f1 - (2 * f2 - 1)),
                ConvBlock(C, 2, 5, 2, deconv=True, out_pad=f0 - (2 * f1 - 1), act="tanh"),
            ]
        )
        self.aux = nn.Linear(C * f2, f0) if cfg.aux_head else None

    # ---- state handling -------------------------------------------------
    def _stateful(self):
        return list(self.enc_gt) + list(self.dprnn) + list(self.dec_gt)

    def state_shapes(self, batch: int = 1):
        f2 = self.f_sizes[2]
        shapes = []
        for m in self._stateful():
            shapes += m.state_shapes(batch, f2)
        return shapes

    def init_states(self, batch: int = 1, device=None):
        return [torch.zeros(s, device=device) for s in self.state_shapes(batch)]

    # ---- forward ----------------------------------------------------------
    def features(self, spec: torch.Tensor) -> torch.Tensor:
        """spec (B, F, T, 2) -> (B, 9, T, F0) power-compressed (mag, re, im) + SFE."""
        re, im = spec[..., 0], spec[..., 1]
        mag = torch.sqrt(re**2 + im**2 + 1e-12)
        scale = mag.pow(self.cfg.compress_power - 1.0)
        feat = torch.stack([mag * scale, re * scale, im * scale], dim=1).transpose(2, 3)  # (B, 3, T, F)
        feat = self.bands.analysis(feat)
        return sfe(feat)

    def forward(self, spec: torch.Tensor, states=None):
        """Returns (enhanced spec (B,F,T,2), new_states, aux_mask or None)."""
        b = spec.shape[0]
        if states is None:
            states = self.init_states(b, spec.device)
        states = list(states)
        new_states = []

        def take(m):
            n = len(m.state_shapes(b, self.f_sizes[2]))
            s = states[:n]
            del states[:n]
            return s

        x = self.features(spec)
        skips = []
        for m in self.enc_conv:
            x = m(x)
            skips.append(x)
        for m in self.enc_gt:
            x, s = m(x, take(m))
            new_states += s
            skips.append(x)
        for m in self.dprnn:
            x, s = m(x, take(m))
            new_states += s
        aux = None
        if self.aux is not None and self.training:
            bb, c, t, f = x.shape
            aux = torch.sigmoid(self.aux(x.permute(0, 2, 1, 3).reshape(bb, t, c * f)))  # (B, T, F0)
        n_skip = len(skips)
        for i, m in enumerate(self.dec_gt):
            x, s = m(x + skips[n_skip - 1 - i], take(m))
            new_states += s
        for j, m in enumerate(self.dec_conv):
            x = m(x + skips[n_skip - 1 - len(self.dec_gt) - j])

        mask = self.bands.synthesis(x).permute(0, 3, 2, 1)  # (B, F, T, 2)
        mr, mi = mask[..., 0], mask[..., 1]
        sr, si = spec[..., 0], spec[..., 1]
        enh = torch.stack([mr * sr - mi * si, mr * si + mi * sr], dim=-1)
        return enh, new_states, aux

    def fuse_grus(self):
        """Inference only: merge grouped GRUs into block-diagonal GRUs (same outputs,
        fewer GRU calls; changes the DPGRNN state shapes). See DPGRNN.fuse."""
        for m in self.dprnn:
            m.fuse()
        return self

    def fold_sfe(self):
        """Inference only: fold each GT block's SFE into its first 1x1 conv (same
        outputs, fewer graph nodes). See GTConvBlock.fold_sfe."""
        for m in (*self.enc_gt, *self.dec_gt):
            m.fold_sfe()
        return self

    def optimize_for_inference(self):
        """Apply every exact inference-only rewrite (fuse_grus, fold_sfe). The result
        gives the same outputs but must not be trained or saved as a training checkpoint."""
        return self.fuse_grus().fold_sfe()

    # ---- convenience ------------------------------------------------------
    def enhance(self, wav: torch.Tensor):
        """Offline enhancement aligned with the input. wav (B, N) -> (B, N), aux."""
        spec = torch.view_as_real(stft(wav, self.cfg.n_fft, self.cfg.hop))  # (B, F, T, 2)
        enh, _, aux = self(spec)
        out = istft(torch.view_as_complex(enh.contiguous()), self.cfg.n_fft, self.cfg.hop, length=wav.shape[-1])
        return out, aux


def count_parameters(model: nn.Module, include_aux: bool = False) -> int:
    n = 0
    for name, p in model.named_parameters():
        if not include_aux and name.startswith("aux."):
            continue
        n += p.numel()
    return n
