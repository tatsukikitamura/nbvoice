"""Run Hush (weya-ai/hush, Apache-2.0) on 8 kHz audio: 8k -> 16k -> Hush -> 8k.

Expects a directory prepared by scripts/setup_hush.sh:
    <hush_dir>/repo            clone of https://github.com/pulp-vision/Hush
    <hush_dir>/model_best.ckpt checkpoint from https://huggingface.co/weya-ai/hush
and the `DeepFilterLib` package (libdf) installed.

Feature extraction and synthesis follow Hush's scripts/infer_single.py
(offline call on the whole signal, delay compensated). Nothing from Hush is
copied into this repository; it is imported from the clone at run time.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

from ..dsp.resample import resample


class HushEnhancer:
    def __init__(self, hush_dir: str, threads: int = 1):
        root = Path(hush_dir)
        repo = root / "repo"
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from libdf import DF, erb, erb_norm, unit_norm  # noqa: F401
        from model.dfnet_se import DfNetSE, as_complex, as_real, get_config, get_norm_alpha

        self._libdf = (DF, erb, erb_norm, unit_norm)
        self._fns = (as_complex, as_real, get_norm_alpha)
        torch.set_num_threads(threads)
        self.config = get_config()
        self.model = DfNetSE(self.config)
        sd = torch.load(root / "model_best.ckpt", map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        try:
            self.model.model.load_state_dict(sd, strict=True)
        except RuntimeError:
            self.model.model.load_state_dict({k.removeprefix("model."): v for k, v in sd.items()}, strict=True)
        self.model.eval()
        self.sr = int(self.config.sr)
        self.t_model = 0.0
        self.t_total = 0.0
        self.audio_sec = 0.0

    @torch.no_grad()
    def enhance_16k(self, audio: np.ndarray) -> np.ndarray:
        DF, erb, erb_norm, unit_norm = self._libdf
        as_complex, as_real, get_norm_alpha = self._fns
        c = self.config
        df = DF(sr=c.sr, fft_size=c.fft_size, hop_size=c.hop_size, nb_bands=c.nb_erb, min_nb_erb_freqs=c.min_nb_freqs)
        n_fft, hop = df.fft_size(), df.hop_size()
        n = len(audio)
        x = np.pad(audio.astype(np.float32), (0, n_fft))[None]
        alpha = get_norm_alpha(df.sr(), hop, c.norm_tau)
        spec_np = df.analysis(x, reset=True)
        erb_feat = torch.as_tensor(erb_norm(erb(spec_np, df.erb_widths()), alpha)).unsqueeze(1)
        spec_feat = as_real(torch.as_tensor(unit_norm(spec_np[..., : c.nb_df], alpha))).unsqueeze(1)
        spec_t = as_real(torch.as_tensor(spec_np)).unsqueeze(1)
        enh = self.model.model(spec_t.clone(), erb_feat, spec_feat)[0]
        enh_c = as_complex(enh.squeeze(1))
        y = np.asarray(df.synthesis(enh_c.numpy(), reset=True), dtype=np.float32)[0]
        d = n_fft - hop
        return y[d : d + n]

    def enhance_8k(self, x8: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        x16 = resample(x8, 8000, self.sr)
        t1 = time.perf_counter()
        y16 = self.enhance_16k(x16)
        t2 = time.perf_counter()
        y8 = resample(y16, self.sr, 8000)[: len(x8)]
        t3 = time.perf_counter()
        self.t_model += t2 - t1
        self.t_total += t3 - t0
        self.audio_sec += len(x8) / 8000
        return y8

    def info(self) -> dict:
        n = sum(p.numel() for p in self.model.model.parameters())
        return {"name": "hush (8k->16k->8k)", "params": int(n), "rtf_note": "offline whole-file PyTorch call, 1 thread; see rtf_* after evaluation"}

    def rtf(self) -> dict:
        if self.audio_sec == 0:
            return {}
        return {"rtf_model_only": self.t_model / self.audio_sec, "rtf_with_resampling": self.t_total / self.audio_sec}
