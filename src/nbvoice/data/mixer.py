"""On-the-fly mixing of clean speech, noise and a competing talker, followed by
a telephone degradation chain.

    primary s  --(near RIR, p)--+
    talker  b  --(far RIR,  p)--+-- SIR --+
    noise   n  ------------------- SNR --+--> sum -> 8 kHz -> band-pass
                                              -> G.711 mu-law -> packet loss -> input
    target  = s convolved with only the early part of its RIR (direct + early_ms),
              then the same 8 kHz conversion and band-pass, but no codec and no loss.

The competing talker is always quieter than the primary (SIR > 0 dB), and gets
more reverberation, so "loud and close" defines the main speaker.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from ..dsp.filters import active_rms, scale_to_ratio, telephone_bandpass
from ..dsp.g711 import ulaw_roundtrip_float
from ..dsp.packet_loss import apply_packet_loss
from ..dsp.resample import resample


@dataclass
class MixConfig:
    fs_src: int = 16000
    fs: int = 8000
    seg_seconds: float = 4.0
    # competing talker
    p_interferer: float = 0.6
    sir_db: tuple = (5.0, 20.0)
    p_interferer_partial: float = 0.3  # talker active only in part of the segment
    # noise
    p_noise: float = 0.9
    snr_db: tuple = (-5.0, 25.0)
    # reverberation
    p_rir_primary: float = 0.3
    p_rir_interferer: float = 0.8
    early_ms: float = 50.0
    # level of the primary talker (active RMS, dBFS)
    level_dbfs: tuple = (-35.0, -15.0)
    # telephone chain (input side; band-pass is also applied to the target)
    p_bandpass: float = 0.8
    low_hz: tuple = (200.0, 350.0)
    high_hz: tuple = (3200.0, 3600.0)
    p_codec: float = 0.8
    p_packet_loss: float = 0.3
    loss_rate: tuple = (0.01, 0.15)
    packet_ms: tuple = (10.0, 20.0)
    mean_burst: tuple = (1.0, 3.0)
    plc_modes: tuple = ("repeat", "pitch", "zero")
    plc_weights: tuple = (0.5, 0.3, 0.2)
    # fixed overrides used to build test conditions (None = sample randomly)
    force: dict = field(default_factory=dict)


def _u(rng, lo_hi):
    lo, hi = lo_hi
    return float(rng.uniform(lo, hi))


class Mixer:
    def __init__(self, cfg: MixConfig, speech, interferers, noise, rir):
        self.cfg = cfg
        self.speech, self.interferers, self.noise, self.rir = speech, interferers, noise, rir

    def _p(self, key, rng):
        """Bernoulli draw for probability `key`, unless forced."""
        f = self.cfg.force
        if key in f:
            return bool(f[key])
        return bool(rng.random() < getattr(self.cfg, key))

    def _val(self, key, rng):
        f = self.cfg.force
        if key in f:
            v = f[key]
            return _u(rng, v) if isinstance(v, (list, tuple)) else float(v)
        return _u(rng, getattr(self.cfg, key))

    def __call__(self, rng: np.random.Generator) -> dict:
        c = self.cfg
        n = int(c.seg_seconds * c.fs_src)
        meta = {}

        s, spk = self.speech.sample(rng, n)
        s_in, s_tgt = s, s
        if self.rir is not None and self._p("p_rir_primary", rng):
            h = self.rir.sample(rng, "near")
            early = h[: int(c.early_ms * 1e-3 * c.fs_src)]
            s_in = signal.fftconvolve(s, h)[:n].astype(np.float32)
            s_tgt = signal.fftconvolve(s, early)[:n].astype(np.float32)
            meta["rir_primary"] = True

        b = np.zeros(n, np.float32)
        if self._p("p_interferer", rng):
            b, _ = self.interferers.sample(rng, n, exclude=spk)
            if self.rir is not None and self._p("p_rir_interferer", rng):
                b = signal.fftconvolve(b, self.rir.sample(rng, "far"))[:n].astype(np.float32)
            if self._p("p_interferer_partial", rng):
                a, e = sorted(rng.integers(0, n, 2))
                env = np.zeros(n, np.float32)
                env[a:e] = 1.0
                b = b * env
            if active_rms(b, c.fs_src) > 1e-6:
                sir = self._val("sir_db", rng)
                b = scale_to_ratio(s_in, b, sir, c.fs_src).astype(np.float32)
                meta["sir_db"] = sir

        nz = np.zeros(n, np.float32)
        if self._p("p_noise", rng):
            nz = self.noise.sample(rng, n)
            snr = self._val("snr_db", rng)
            nz = scale_to_ratio(s_in, nz, snr, c.fs_src).astype(np.float32)
            meta["snr_db"] = snr

        # level
        level = self._val("level_dbfs", rng)
        g = 10 ** (level / 20) / (active_rms(s_in, c.fs_src) + 1e-9)
        mix = (s_in + b + nz) * g
        peak = np.max(np.abs(mix))
        if peak > 0.99:
            g *= 0.99 / peak
            mix = (s_in + b + nz) * g
        comps = {"noisy": mix, "clean": s_tgt * g, "interferer": b * g, "noise": nz * g}
        comps = {k: resample(v, c.fs_src, c.fs) for k, v in comps.items()}

        if self._p("p_bandpass", rng):
            lo, hi = self._val("low_hz", rng), self._val("high_hz", rng)
            comps = {k: telephone_bandpass(v, c.fs, lo, hi) for k, v in comps.items()}
            meta["bandpass"] = (lo, hi)
        x = comps["noisy"]
        if self._p("p_codec", rng):
            x = ulaw_roundtrip_float(x)
            meta["codec"] = "ulaw"
        if self._p("p_packet_loss", rng):
            rate = self._val("loss_rate", rng)
            pk = float(c.force.get("packet_ms", rng.choice(c.packet_ms)))
            burst = self._val("mean_burst", rng)
            plc = c.force.get("plc", rng.choice(c.plc_modes, p=np.array(c.plc_weights) / np.sum(c.plc_weights)))
            x, lost = apply_packet_loss(x, c.fs, rate, pk, burst, str(plc), rng)
            meta.update(loss_rate=rate, packet_ms=pk, plc=str(plc), lost_fraction=float(lost.mean()))
        comps["noisy"] = x.astype(np.float32)
        comps = {k: v.astype(np.float32) for k, v in comps.items()}
        comps["meta"] = meta
        return comps
