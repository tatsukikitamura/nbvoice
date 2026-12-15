"""Building blocks for an 8 kHz GTCRN-style network.

Written from scratch after the GTCRN paper/architecture
(Rong et al., ICASSP 2024; reference code MIT-licensed, see NOTICE).

Every module that looks at past frames takes its state explicitly and returns
the new state, so the same code runs offline (all frames at once, zero initial
state) and in streaming (one frame at a time). Kernels along time are causal.
Tensor layout inside the network: (B, C, T, F).
"""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    """Frequency-only conv (time kernel 1) + BN + activation."""

    def __init__(self, cin, cout, k_f=5, stride_f=2, groups=1, deconv=False, out_pad=0, act="prelu"):
        super().__init__()
        pad = (0, (k_f - 1) // 2)
        if deconv:
            self.conv = nn.ConvTranspose2d(cin, cout, (1, k_f), (1, stride_f), pad, output_padding=(0, out_pad), groups=groups)
        else:
            self.conv = nn.Conv2d(cin, cout, (1, k_f), (1, stride_f), pad, groups=groups)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.Tanh() if act == "tanh" else nn.PReLU(cout)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


def sfe(x: torch.Tensor, k: int = 3) -> torch.Tensor:
    """Subband feature extraction: stack k neighbouring bins along channels."""
    p = (k - 1) // 2
    xp = nn.functional.pad(x, (p, p))
    f = x.shape[-1]
    return torch.cat([xp[..., i : i + f] for i in range(k)], dim=1)


class TRA(nn.Module):
    """Temporal recurrent attention: per-channel gain from a GRU over frame energy."""

    def __init__(self, channels: int):
        super().__init__()
        self.hidden = channels * 2
        self.gru = nn.GRU(channels, self.hidden, batch_first=True)
        self.fc = nn.Linear(self.hidden, channels)

    def state_shapes(self, b, f):
        return [(1, b, self.hidden)]

    def forward(self, x, states):
        z = x.pow(2).mean(dim=-1).transpose(1, 2)  # (B, T, C)
        a, h = self.gru(z, states[0])
        a = torch.sigmoid(self.fc(a)).transpose(1, 2).unsqueeze(-1)  # (B, C, T, 1)
        return x * a, [h]


class CausalDWConv(nn.Module):
    """Depthwise conv, causal along time via an explicit cache of past frames."""

    def __init__(self, channels, k_t=3, k_f=3, dil_t=1):
        super().__init__()
        self.ctx = (k_t - 1) * dil_t
        self.channels = channels
        self.conv = nn.Conv2d(channels, channels, (k_t, k_f), padding=(0, (k_f - 1) // 2), dilation=(dil_t, 1), groups=channels)

    def state_shapes(self, b, f):
        return [(b, self.channels, self.ctx, f)]

    def forward(self, x, states):
        xc = torch.cat([states[0], x], dim=2)
        return self.conv(xc), [xc[:, :, -self.ctx :]]


class GTConvBlock(nn.Module):
    """Grouped temporal conv block (GTCRN): half the channels pass through,
    the other half go through SFE -> 1x1 -> causal dilated DW conv -> 1x1 -> TRA,
    then the two halves are channel-shuffled."""

    def __init__(self, channels, hidden, dil_t):
        super().__init__()
        half = channels // 2
        self.pw1 = nn.Conv2d(half * 3, hidden, 1)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.act1 = nn.PReLU(hidden)
        self.dw = CausalDWConv(hidden, 3, 3, dil_t)
        self.bn2 = nn.BatchNorm2d(hidden)
        self.act2 = nn.PReLU(hidden)
        self.pw2 = nn.Conv2d(hidden, half, 1)
        self.bn3 = nn.BatchNorm2d(half)
        self.tra = TRA(half)
        self.sfe_folded = False

    def fold_sfe(self):
        """Inference only: fold SFE into pw1 (same outputs, fewer graph nodes).

        sfe() stacks bins f-1, f, f+1 (zero-padded) along channels, so input channel
        i * half + c of the 1x1 pw1 sees bin f + i - 1 of channel c. That is a
        (1, 3) conv along frequency with padding 1, whose tap i is the old weight
        of channel i * half + c. In streaming this removes a Pad, three Slices and
        a Concat per block."""
        if self.sfe_folded:
            return self
        w = self.pw1.weight  # (hidden, 3 * half, 1, 1)
        hidden, half = w.shape[0], w.shape[1] // 3
        conv = nn.Conv2d(half, hidden, (1, 3), padding=(0, 1)).to(w.device, w.dtype)
        with torch.no_grad():
            conv.weight.copy_(w[:, :, 0, 0].reshape(hidden, 3, half).permute(0, 2, 1).unsqueeze(2))
            conv.bias.copy_(self.pw1.bias)
        self.pw1 = conv
        self.sfe_folded = True
        return self

    def state_shapes(self, b, f):
        return self.dw.state_shapes(b, f) + self.tra.state_shapes(b, f)

    def forward(self, x, states):
        x1, x2 = torch.chunk(x, 2, dim=1)
        h = self.act1(self.bn1(self.pw1(x1 if self.sfe_folded else sfe(x1))))
        h, s_dw = self.dw(h, states[:1])
        h = self.act2(self.bn2(h))
        h = self.bn3(self.pw2(h))
        h, s_tra = self.tra(h, states[1:])
        b, c, t, f = h.shape
        y = torch.stack([h, x2], dim=2).reshape(b, 2 * c, t, f)  # channel shuffle
        return y, s_dw + s_tra


class GroupedGRU(nn.Module):
    """GRU split into `groups` independent GRUs over channel groups."""

    def __init__(self, din, hidden, groups=2, bidirectional=False):
        super().__init__()
        assert din % groups == 0 and hidden % groups == 0
        self.groups = groups
        self.ndir = 2 if bidirectional else 1
        hg = hidden // groups // self.ndir
        self.hg = hg
        self.rnns = nn.ModuleList(
            nn.GRU(din // groups, hg, batch_first=True, bidirectional=bidirectional) for _ in range(groups)
        )

    def forward(self, x, h0=None):
        """x (N, L, din); h0 (groups*ndir, N, hg) or None."""
        xs = torch.chunk(x, self.groups, dim=-1)
        outs, hs = [], []
        for g, rnn in enumerate(self.rnns):
            hg0 = None if h0 is None else h0[g * self.ndir : (g + 1) * self.ndir]
            o, h = rnn(xs[g], hg0)
            outs.append(o)
            hs.append(h)
        return torch.cat(outs, dim=-1), torch.cat(hs, dim=0)


def _block_diag_gru(rnns: list, bidirectional: bool) -> nn.GRU:
    """One GRU equivalent to running `rnns` (same shapes) side by side on split inputs.

    GRU gates act element-wise on hidden units, so with block-diagonal input and
    recurrent weights each group's hidden units only see that group's input and
    hidden state: the result equals the separate GRUs exactly (up to float rounding).
    Output columns: [group0 .. groupG-1] per direction, directions concatenated.
    """
    g = len(rnns)
    r0 = rnns[0]
    ig, hg = r0.input_size, r0.hidden_size
    fused = nn.GRU(g * ig, g * hg, batch_first=True, bidirectional=bidirectional)
    suffixes = ["_l0", "_l0_reverse"] if bidirectional else ["_l0"]
    with torch.no_grad():
        for suf in suffixes:
            w_ih = torch.zeros(3 * g * hg, g * ig)
            w_hh = torch.zeros(3 * g * hg, g * hg)
            b_ih = torch.zeros(3 * g * hg)
            b_hh = torch.zeros(3 * g * hg)
            for i, r in enumerate(rnns):
                for k in range(3):  # gates r, z, n
                    rows = slice(k * g * hg + i * hg, k * g * hg + (i + 1) * hg)
                    src = slice(k * hg, (k + 1) * hg)
                    w_ih[rows, i * ig : (i + 1) * ig] = getattr(r, "weight_ih" + suf)[src]
                    w_hh[rows, i * hg : (i + 1) * hg] = getattr(r, "weight_hh" + suf)[src]
                    b_ih[rows] = getattr(r, "bias_ih" + suf)[src]
                    b_hh[rows] = getattr(r, "bias_hh" + suf)[src]
            getattr(fused, "weight_ih" + suf).copy_(w_ih)
            getattr(fused, "weight_hh" + suf).copy_(w_hh)
            getattr(fused, "bias_ih" + suf).copy_(b_ih)
            getattr(fused, "bias_hh" + suf).copy_(b_hh)
    return fused


class DPGRNN(nn.Module):
    """Dual-path grouped RNN: bidirectional GRU across frequency within a frame
    (no time context, so still causal), then causal GRU across time per band."""

    def __init__(self, channels, n_freq, hidden, groups=2):
        super().__init__()
        self.c, self.f, self.h = channels, n_freq, hidden
        self.groups = groups
        self.intra = GroupedGRU(channels, hidden, groups, bidirectional=True)
        self.intra_fc = nn.Linear(hidden, channels)
        self.intra_ln = nn.LayerNorm((n_freq, channels), eps=1e-8)
        self.inter = GroupedGRU(channels, hidden, groups, bidirectional=False)
        self.inter_fc = nn.Linear(hidden, channels)
        self.inter_ln = nn.LayerNorm((n_freq, channels), eps=1e-8)

        self.fused = False

    def fuse(self):
        """Inference only: replace each grouped GRU by one block-diagonal GRU.

        Same outputs, half the GRU calls. The state becomes (1, B*F, H) instead of
        (groups, B*F, H/groups); the intra output column order changes from
        [g0 fwd, g0 bwd, g1 fwd, ...] to [all fwd, all bwd], which is absorbed into
        the input columns of intra_fc. Training should use the unfused model
        (gradients would leak into the zero blocks)."""
        if self.fused:
            return self
        g, hg = self.groups, self.intra.hg
        perm = []  # fused column j holds original column perm[j]
        for d in range(2):
            for i in range(g):
                perm += [i * 2 * hg + d * hg + k for k in range(hg)]
        with torch.no_grad():
            self.intra_fc.weight.copy_(self.intra_fc.weight[:, perm])
        self.intra = _block_diag_gru(list(self.intra.rnns), bidirectional=True)
        self.inter = _block_diag_gru(list(self.inter.rnns), bidirectional=False)
        self.fused = True
        return self

    def state_shapes(self, b, f):
        if self.fused:
            return [(1, b * self.f, self.h)]
        return [(self.groups, b * self.f, self.h // self.groups)]

    def forward(self, x, states):
        b, c, t, f = x.shape
        x = x.permute(0, 2, 3, 1)  # (B, T, F, C)
        y, _ = self.intra(x.reshape(b * t, f, c))
        y = self.intra_ln(self.intra_fc(y).reshape(b, t, f, c))
        x = x + y
        z = x.permute(0, 2, 1, 3).reshape(b * f, t, c)
        z, h = self.inter(z, states[0])
        z = self.inter_fc(z).reshape(b, f, t, c).permute(0, 2, 1, 3)
        x = x + self.inter_ln(z)
        return x.permute(0, 3, 1, 2), [h]
