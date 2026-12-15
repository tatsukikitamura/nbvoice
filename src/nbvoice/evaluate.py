"""Evaluate an enhancer on a test set written by nbvoice.testset.

    python -m nbvoice.evaluate --testset data/testset --enhancer onnx:runs/x/model.onnx --out results/x.json
    enhancer kinds:  noisy | onnx:<model.onnx> | ckpt:<best.ckpt> | hush:<hush_dir>
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from .metrics import all_metrics
from .testset import group_of


def make_enhancer(spec: str):
    """Return (callable wav8k -> wav8k aligned, info dict)."""
    kind, _, arg = spec.partition(":")
    if kind == "noisy":
        return (lambda x: x), {"name": "noisy (unprocessed)"}
    if kind == "onnx":
        from .infer_stream import OnnxStreamer, measure_rtf

        st = OnnxStreamer(arg, threads=1)
        info = {"name": f"onnx:{arg}", "onnx_bytes": os.path.getsize(arg), **measure_rtf(st)}
        try:
            import onnx

            m = onnx.load(arg)
            info["params"] = int(sum(int(np.prod(t.dims)) for t in m.graph.initializer if t.data_type == 1))
            info["params_note"] = "float initializers in the ONNX graph (BN folded/constants included)"
        except Exception:
            pass
        return st.process, info
    if kind == "ckpt":
        import torch

        from .models.gtcrn8k import count_parameters
        from .train import load_model

        model = load_model(arg)

        def run(x):
            with torch.no_grad():
                y, _ = model.enhance(torch.from_numpy(x)[None])
            return y[0].numpy()

        return run, {"name": f"ckpt:{arg}", "params": count_parameters(model)}
    if kind == "hush":
        from .baselines.hush import HushEnhancer

        h = HushEnhancer(arg)
        return h.enhance_8k, h.info()
    raise ValueError(spec)


def evaluate(testset, enhance, limit=None) -> dict:
    root = Path(testset)
    conds = json.load(open(root / "conditions.json"))["conditions"]
    per_cond = {}
    for name in conds:
        files = sorted((root / name / "noisy").glob("*.wav"))[:limit]
        rows = []
        for fpath in files:
            x, fs = sf.read(fpath, dtype="float32")
            ref, _ = sf.read(root / name / "clean" / fpath.name, dtype="float32")
            assert fs == 8000
            rows.append(all_metrics(ref, enhance(x), fs))
        per_cond[name] = _mean(rows)
    groups = defaultdict(list)
    for name, m in per_cond.items():
        groups[group_of(name)].append(m)
    per_group = {g: {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0] if k != "n"} for g, ms in groups.items()}
    return {"per_condition": per_cond, "per_group": per_group}


def _mean(rows):
    out = {"n": len(rows)}
    for k in rows[0]:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        out[k] = float(np.nanmean(vals)) if np.isfinite(vals).any() else math.nan
        out[f"{k}_nan"] = int(np.isnan(vals).sum())
    return out


def to_markdown(results: dict[str, dict]) -> str:
    """results: {system name: evaluate() output (+ 'info')}"""
    names = list(results)
    first = results[names[0]]
    lines = ["| condition | " + " | ".join(f"{n} PESQ-NB / STOI / SI-SDR" for n in names) + " |", "|---" * (len(names) + 1) + "|"]
    for cond in list(first["per_condition"]) + [f"[{g}]" for g in first["per_group"]]:
        cells = []
        for n in names:
            r = results[n]
            m = r["per_group"][cond[1:-1]] if cond.startswith("[") else r["per_condition"][cond]
            cells.append(f"{m['pesq_nb']:.2f} / {m['stoi']:.3f} / {m['si_sdr']:.2f}")
        lines.append(f"| {cond} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", required=True)
    ap.add_argument("--enhancer", action="append", required=True, help="may be given several times")
    ap.add_argument("--out", required=True, help="output .json (a .md table is written next to it)")
    ap.add_argument("--limit", type=int, default=None, help="files per condition")
    args = ap.parse_args(argv)
    results = {}
    for spec in args.enhancer:
        enh, info = make_enhancer(spec)
        r = evaluate(args.testset, enh, args.limit)
        r["info"] = info
        results[info["name"]] = r
        print(json.dumps({"system": info["name"], "per_group": r["per_group"], "info": info}, indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)
    md = to_markdown(results)
    Path(args.out).with_suffix(".md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
