"""Evaluate an enhancer on a test set written by nbvoice.testset.

    python -m nbvoice.evaluate --testset data/testset --enhancer onnx:runs/x/model.onnx --out results/x.json
    enhancer kinds:  noisy | onnx:<model.onnx> | ckpt:<best.ckpt> | hush:<hush_dir>

Aggregation: a group (A / B / C) is the mean of its conditions, and "overall" is
the mean of the groups, so every group counts the same however many conditions
it has.

Uncertainty: 95 % percentile bootstrap intervals over the items of each
condition (items are resampled within each condition, conditions independently).
`paired_diff` compares two systems on the same items with the same resampling,
which is what tells whether a difference between them is larger than the noise
of a small test set.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf

from .metrics import all_metrics
from .testset import group_of

METRICS = ("pesq_nb", "stoi", "si_sdr")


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
        from .models.gtcrn8k import count_parameters
        from .train import load_model

        model = load_model(arg)
        n_params = count_parameters(model)
        model.optimize_for_inference()  # inference only: same outputs, faster (see GTCRN8k.optimize_for_inference)
        return torch_enhancer(model), {"name": f"ckpt:{arg}", "params": n_params}
    if kind == "hush":
        from .baselines.hush import HushEnhancer

        h = HushEnhancer(arg)
        return h.enhance_8k, h.info()
    raise ValueError(spec)


def torch_enhancer(model):
    """Whole-file PyTorch enhancement (numerically the same as ONNX streaming, see tests)."""
    import torch

    device = next(model.parameters()).device

    def run(x):
        with torch.no_grad():
            y, _ = model.enhance(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None].to(device))
        return y[0].cpu().numpy()

    return run


def read_conditions(testset) -> dict:
    return json.load(open(Path(testset) / "conditions.json"))


def evaluate(testset, enhance, limit=None, n_boot: int = 2000, seed: int = 0) -> dict:
    """Score `enhance` on every item. n_boot=0 skips the confidence intervals."""
    root = Path(testset)
    meta = read_conditions(root)
    items = {}
    for name in meta["conditions"]:
        files = sorted((root / name / "noisy").glob("*.wav"))[:limit]
        rows = []
        for fpath in files:
            x, fs = sf.read(fpath, dtype="float32")
            ref, _ = sf.read(root / name / "clean" / fpath.name, dtype="float32")
            assert fs == 8000
            rows.append(all_metrics(ref, enhance(x), fs))
        items[name] = {k: [float(r[k]) for r in rows] for k in METRICS}
    return {**summarize(items, n_boot, seed), "split": meta.get("split")}


# ---- statistics -----------------------------------------------------------


def _nanmean(a, axis=None):
    a = np.asarray(a, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices -> NaN
        return np.nanmean(a, axis=axis)


def _ci(boot: np.ndarray) -> list[float]:
    boot = boot[np.isfinite(boot)]
    if boot.size == 0:
        return [math.nan, math.nan]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [float(lo), float(hi)]


def _boot_idx(n: int, n_boot: int, seed: int, cond_index: int) -> np.ndarray:
    # Seeded per condition, so two systems scored on the same test set get the
    # same resampling (needed for paired differences).
    return np.random.default_rng([seed, cond_index]).integers(0, n, (n_boot, n))


def summarize(items: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """items: {condition: {metric: [value per item]}} -> per_condition / per_group / overall."""
    conds = list(items)
    groups: dict[str, list[str]] = {}
    for c in conds:
        groups.setdefault(group_of(c), []).append(c)
    metrics = list(next(iter(items.values()))) if items else []

    per_cond: dict[str, dict] = {}
    for c in conds:
        m: dict = {"n": len(items[c][metrics[0]]) if metrics else 0}
        for k in metrics:
            v = np.asarray(items[c][k], dtype=np.float64)
            m[k] = float(_nanmean(v)) if v.size else math.nan
            m[f"{k}_nan"] = int(np.isnan(v).sum())
        per_cond[c] = m
    per_group: dict[str, dict] = {g: {k: float(_nanmean([per_cond[c][k] for c in cs])) for k in metrics} for g, cs in groups.items()}
    overall: dict = {k: float(_nanmean([per_group[g][k] for g in groups])) for k in metrics}

    if n_boot and metrics:
        boot = {}  # condition -> metric -> (n_boot,)
        for ci, c in enumerate(conds):
            n = per_cond[c]["n"]
            if n == 0:
                boot[c] = {k: np.full(n_boot, np.nan) for k in metrics}
                continue
            idx = _boot_idx(n, n_boot, seed, ci)
            boot[c] = {k: _nanmean(np.asarray(items[c][k], dtype=np.float64)[idx], axis=1) for k in metrics}
            for k in metrics:
                per_cond[c][f"{k}_ci95"] = _ci(boot[c][k])
        gboot = {g: {k: _nanmean(np.stack([boot[c][k] for c in cs]), axis=0) for k in metrics} for g, cs in groups.items()}
        for g in groups:
            for k in metrics:
                per_group[g][f"{k}_ci95"] = _ci(gboot[g][k])
        for k in metrics:
            overall[f"{k}_ci95"] = _ci(_nanmean(np.stack([gboot[g][k] for g in groups]), axis=0))
    return {"per_condition": per_cond, "per_group": per_group, "overall": overall, "items": items}


def paired_diff(ra: dict, rb: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """a - b on the same items. Items where either side is NaN are left out."""
    if list(ra["items"]) != list(rb["items"]):
        raise ValueError("the two results were computed on different conditions")
    diff = {}
    for c, da in ra["items"].items():
        db = rb["items"][c]
        diff[c] = {}
        for k in da:
            a, b = np.asarray(da[k], dtype=np.float64), np.asarray(db[k], dtype=np.float64)
            if a.shape != b.shape:
                raise ValueError(f"{c}: different number of items ({a.size} vs {b.size})")
            diff[c][k] = list(a - b)  # NaN on either side stays NaN and is ignored by nanmean
    return summarize(diff, n_boot, seed)


# ---- reporting ------------------------------------------------------------


def _fmt_ci(m: dict, k: str, f: str) -> str:
    v = m[k]
    ci = m.get(f"{k}_ci95")
    s = f.format(v)
    return s if ci is None else f"{s} [{f.format(ci[0])}, {f.format(ci[1])}]"


_FMT = {"pesq_nb": "{:.2f}", "stoi": "{:.3f}", "si_sdr": "{:.2f}"}
_LABEL = {"pesq_nb": "PESQ-NB", "stoi": "STOI", "si_sdr": "SI-SDR"}


def _metrics_of(r: dict) -> list[str]:
    first = next(iter(r["items"].values()))
    return [k for k in METRICS if k in first] + [k for k in first if k not in METRICS]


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


def ci_markdown(results: dict[str, dict]) -> str:
    """Group and overall means with 95 % bootstrap intervals, one row per system and group."""
    ks = _metrics_of(next(iter(results.values())))
    lines = ["| system | group | " + " | ".join(_LABEL.get(k, k) for k in ks) + " |", "|---" * (len(ks) + 2) + "|"]
    for name, r in results.items():
        rows = list(r["per_group"].items()) + [("overall", r["overall"])]
        for g, m in rows:
            if f"{ks[0]}_ci95" not in m:
                continue
            lines.append(f"| {name} | {g} | " + " | ".join(_fmt_ci(m, k, _FMT.get(k, "{:.3f}")) for k in ks) + " |")
    return "\n".join(lines)


def diff_markdown(ra: dict, rb: dict, name_a: str, name_b: str, n_boot: int = 2000, seed: int = 0) -> str:
    """Paired difference a - b per group and overall. `*` = the 95 % interval excludes 0."""
    d = paired_diff(ra, rb, n_boot, seed)
    ks = _metrics_of(d)
    lines = [f"Paired difference: {name_a} − {name_b} (mean [95 % CI]; * = interval excludes 0)", "",
             "| group | " + " | ".join(_LABEL.get(k, k) for k in ks) + " |", "|---" * (len(ks) + 1) + "|"]
    for g, m in list(d["per_group"].items()) + [("overall", d["overall"])]:
        cells = []
        for k in ks:
            f = "{:+.2f}" if k != "stoi" else "{:+.3f}"
            ci = m.get(f"{k}_ci95", [math.nan, math.nan])
            sig = "*" if (ci[0] > 0 or ci[1] < 0) else ""
            cells.append(f"{f.format(m[k])} [{f.format(ci[0])}, {f.format(ci[1])}]{sig}")
        lines.append(f"| {g} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", required=True)
    ap.add_argument("--enhancer", action="append", required=True, help="may be given several times")
    ap.add_argument("--out", required=True, help="output .json (a .md table is written next to it)")
    ap.add_argument("--limit", type=int, default=None, help="files per condition")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples for the 95 %% intervals (0 = off)")
    ap.add_argument("--diff", action="append", default=[], metavar="I,J",
                    help="also report the paired difference enhancer I - enhancer J (0-based order of --enhancer)")
    args = ap.parse_args(argv)
    results = {}
    for spec in args.enhancer:
        enh, info = make_enhancer(spec)
        r = evaluate(args.testset, enh, args.limit, n_boot=args.n_boot)
        r["info"] = info
        results[info["name"]] = r
        print(json.dumps({"system": info["name"], "per_group": r["per_group"], "overall": r["overall"], "info": info}, indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)
    names = list(results)
    parts = [to_markdown(results)]
    if args.n_boot:
        parts.append(ci_markdown(results))
        for spec in args.diff:
            i, j = (int(t) for t in spec.split(","))
            parts.append(diff_markdown(results[names[i]], results[names[j]], names[i], names[j], args.n_boot))
    md = "\n\n".join(parts)
    Path(args.out).with_suffix(".md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
