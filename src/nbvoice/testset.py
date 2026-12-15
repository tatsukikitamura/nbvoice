"""Fixed test conditions and test-set writer.

A  noise only        : SNR {0, 5, 10, 15} dB
B  competing talker  : noise (SNR 5-15 dB) + talker at SIR {5, 10, 15} dB
C  codec degradation : A- and B-type mixtures + band-pass 300-3400 Hz + G.711 mu-law
                       + packet loss {0, 5, 10} % (20 ms packets, "repeat" concealment)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from .data.datasets import build_mixer

_CLEAN = dict(p_rir_primary=0, p_bandpass=0, p_codec=0, p_packet_loss=0, p_interferer_partial=0)


def conditions() -> dict:
    conds = {}
    for snr in (0, 5, 10, 15):
        conds[f"A_noise_snr{snr}"] = dict(_CLEAN, p_interferer=0, p_noise=1, snr_db=snr)
    for sir in (5, 10, 15):
        conds[f"B_talker_sir{sir}"] = dict(_CLEAN, p_interferer=1, sir_db=sir, p_noise=1, snr_db=(5, 15))
    codec = dict(p_bandpass=1, low_hz=300, high_hz=3400, p_codec=1, packet_ms=20, mean_burst=1.5, plc="repeat")
    for loss in (0, 5, 10):
        lossd = dict(p_packet_loss=1 if loss > 0 else 0, loss_rate=loss / 100)
        conds[f"C_noise_loss{loss}"] = dict(_CLEAN, **codec, **lossd, p_interferer=0, p_noise=1, snr_db=(0, 15))
        conds[f"C_talker_loss{loss}"] = dict(
            _CLEAN, **codec, **lossd, p_interferer=1, sir_db=(5, 15), p_noise=1, snr_db=(5, 15)
        )
    return conds


def group_of(cond: str) -> str:
    return cond.split("_")[0]


def write_testset(data_cfg: dict, out_dir, n_per_condition: int, seconds: float = 4.0, seed: int = 2024, split="test"):
    out = Path(out_dir)
    data_cfg = json.loads(json.dumps(data_cfg))
    data_cfg.setdefault("mix", {})["seg_seconds"] = seconds
    conds = conditions()
    for ci, (name, force) in enumerate(conds.items()):
        mixer = build_mixer(data_cfg, split, force=force)
        (out / name / "noisy").mkdir(parents=True, exist_ok=True)
        (out / name / "clean").mkdir(parents=True, exist_ok=True)
        with open(out / name / "meta.jsonl", "w") as f:
            for i in range(n_per_condition):
                d = mixer(np.random.default_rng([seed, ci, i]))
                fn = f"{i:04d}.wav"
                sf.write(out / name / "noisy" / fn, d["noisy"], mixer.cfg.fs, subtype="FLOAT")
                sf.write(out / name / "clean" / fn, d["clean"], mixer.cfg.fs, subtype="FLOAT")
                f.write(json.dumps({"file": fn, **{k: v for k, v in d["meta"].items()}}, default=str) + "\n")
    with open(out / "conditions.json", "w") as f:
        json.dump(
            {"split": split, "seed": seed, "n_per_condition": n_per_condition, "seconds": seconds, "conditions": conds},
            f, indent=1, default=str,
        )
    return list(conds)
