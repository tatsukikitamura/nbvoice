"""Training entry point.

    python -m nbvoice.train --config configs/train/smoke.yaml --out runs/smoke

From Python (e.g. a hyper-parameter search), call `train(cfg, out, on_eval=...)`
with a config dict as returned by `load_train_config`. `on_eval(step, record)` is
called after every validation; raising from it (e.g. optuna.TrialPruned) stops
training and propagates the exception.

Checkpoint selection
--------------------
`best.ckpt` is the checkpoint with the best `train.select_metric`. The loss on
the on-the-fly validation mixtures (`val_loss`) depends on the loss weights and
on the training data mix, so it cannot be compared across runs that change
either. A fixed dev set fixes that:

    train:
      dev:
        testset: data/devset     # written by scripts/make_testset.py --split val
        limit: null              # items per condition (null = all)
        score: {pesq_nb: 1.0, stoi: 5.0}   # optional; defines dev_score
      select_metric: dev_pesq_nb # default: dev_pesq_nb when a dev set is given, else val_loss

Dev metrics are logged as dev_<metric> (mean over groups A/B/C) and
dev_<group>_<metric>. Metrics ending in "loss" are minimised, all others maximised.
A dev set written from the test split is refused: selecting on it would leak the test set.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import load_train_config, model_config_from_dict, model_config_to_dict
from .data.datasets import MixDataset, build_mixer
from .evaluate import METRICS, evaluate, read_conditions, torch_enhancer
from .losses import Loss, si_sdr
from .models.gtcrn8k import GTCRN8k, count_parameters


def lr_at(step, total, base, warmup, final=1e-6):
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return final + 0.5 * (base - final) * (1 + math.cos(math.pi * t))


def save_ckpt(path, model, cfg, step, extra=None):
    torch.save(
        {"model_cfg": model_config_to_dict(model.cfg), "state_dict": model.state_dict(), "step": step, "train_cfg": cfg, **(extra or {})},
        path,
    )


def load_model(ckpt_path, map_location="cpu") -> GTCRN8k:
    ck = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    model = GTCRN8k(model_config_from_dict(ck["model_cfg"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def validate(model, loader, loss_fn):
    model.eval()
    tot, n, sdr_in, sdr_out = 0.0, 0, 0.0, 0.0
    for batch in loader:
        est, _ = model.enhance(batch["noisy"])
        loss, _ = loss_fn(est, batch)
        bs = batch["noisy"].shape[0]
        tot += float(loss) * bs
        sdr_in += float(si_sdr(batch["noisy"], batch["clean"]).sum())
        sdr_out += float(si_sdr(est, batch["clean"]).sum())
        n += bs
    model.train()
    return {"val_loss": tot / n, "val_sisdr_in": sdr_in / n, "val_sisdr_out": sdr_out / n}


# ---- dev set ----------------------------------------------------------------


def check_dev_config(dev: dict) -> None:
    root = Path(dev["testset"])
    if not (root / "conditions.json").exists():
        raise FileNotFoundError(f"dev set not found: {root} (write one with scripts/make_testset.py --split val)")
    split = read_conditions(root).get("split")
    if split == "test" and not dev.get("allow_test_split", False):
        raise ValueError(
            f"dev set {root} was written from the test split; selecting checkpoints on it leaks the test set. "
            "Write a dev set with `scripts/make_testset.py --split val`."
        )
    if split is None:
        warnings.warn(f"dev set {root} does not record its split (written before this check existed); make sure it is not the test set")


def dev_metrics(model, dev: dict) -> dict:
    was_training = model.training
    model.eval()
    try:
        r = evaluate(dev["testset"], torch_enhancer(model), dev.get("limit"), n_boot=0)
    finally:
        model.train(was_training)
    out = {f"dev_{k}": r["overall"][k] for k in METRICS}
    for g, m in r["per_group"].items():
        out.update({f"dev_{g}_{k}": m[k] for k in METRICS})
    weights = dev.get("score")
    if weights:
        out["dev_score"] = float(sum(float(w) * r["overall"][k] for k, w in weights.items()))
    return out


def _mode(metric: str) -> str:
    return "min" if metric.endswith("loss") else "max"


def _better(new, best, mode) -> bool:
    if new is None or not math.isfinite(new):
        return False
    if best is None:
        return True
    return new < best if mode == "min" else new > best


def _resolve_selection(tc: dict) -> tuple[str, dict | None]:
    dev = tc.get("dev")
    if dev is not None and not dev.get("testset"):
        raise ValueError("train.dev needs a `testset` path")
    metric = tc.get("select_metric") or ("dev_pesq_nb" if dev else "val_loss")
    if metric.startswith("dev_"):
        if not dev:
            raise ValueError(f"select_metric {metric!r} needs a dev set (train.dev.testset)")
        if metric == "dev_score" and not dev.get("score"):
            raise ValueError("select_metric dev_score needs train.dev.score weights")
        needs_pesq = "pesq" in metric or (metric == "dev_score" and "pesq_nb" in dev["score"])
        if needs_pesq:
            try:
                import pesq  # noqa: F401
            except ImportError as e:
                raise ImportError(f"select_metric {metric!r} needs the `pesq` package (pip install -e '.[eval]')") from e
        unknown = set(dev.get("score") or {}) - set(METRICS)
        if unknown:
            raise ValueError(f"unknown metrics in train.dev.score: {sorted(unknown)} (known: {METRICS})")
    elif metric not in ("val_loss", "val_sisdr_out"):
        raise ValueError(f"unknown select_metric {metric!r}")
    return metric, dev


# ---- training -----------------------------------------------------------------


def train(cfg: dict, out, on_eval=None) -> dict:
    """Train with a loaded config. Returns a summary (also written to out/summary.json)."""
    tc = cfg["train"]
    select_metric, dev = _resolve_selection(tc)
    mode = _mode(select_metric)
    if dev:
        check_dev_config(dev)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(tc.get("seed", 0))
    torch.set_num_threads(tc.get("threads", 4))

    model = GTCRN8k(model_config_from_dict(cfg["model"]))
    n_params = count_parameters(model)
    print(f"params (inference): {n_params}  incl. aux head: {count_parameters(model, True)}")
    print(f"checkpoint selection: {select_metric} ({mode})")

    data_cfg = cfg["data"]
    bs, steps = tc["batch_size"], tc["steps"]
    train_ds = MixDataset(build_mixer(data_cfg, "train"), n_items=bs * steps, seed=tc.get("seed", 0))
    val_ds = MixDataset(build_mixer(data_cfg, "val"), n_items=tc.get("val_items", 64), seed=1234, fixed=True)
    nw = tc.get("num_workers", 2)
    train_dl = DataLoader(train_ds, batch_size=bs, num_workers=nw, persistent_workers=nw > 0, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=bs, num_workers=nw)

    loss_fn = Loss(**tc.get("loss", {}))
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc.get("weight_decay", 0.01))
    best, best_step, best_rec, last_rec = None, None, None, None
    t0 = time.time()
    model.train()
    with open(out / "log.jsonl", "a") as log:

        def emit(rec):
            print(json.dumps(rec))
            log.write(json.dumps(rec) + "\n")
            log.flush()

        for step, batch in enumerate(train_dl):
            if step >= steps:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step, steps, tc["lr"], tc.get("warmup", 100))
            est, aux = model.enhance(batch["noisy"])
            loss, parts = loss_fn(est, batch, aux, model.bands)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.get("grad_clip", 1.0))
            opt.step()
            if step % tc.get("log_every", 20) == 0:
                emit({"step": step, "lr": opt.param_groups[0]["lr"], "sec": round(time.time() - t0, 1), **parts})
            if (step + 1) % tc.get("val_every", 200) == 0 or step + 1 == steps:
                v = validate(model, val_dl, loss_fn)
                if dev:
                    v.update(dev_metrics(model, dev))
                rec = {"step": step + 1, "sec": round(time.time() - t0, 1), **v}
                emit(rec)
                last_rec = rec
                save_ckpt(out / "last.ckpt", model, cfg, step + 1, v)
                if _better(v.get(select_metric), best, mode):
                    best, best_step, best_rec = v[select_metric], step + 1, rec
                    save_ckpt(out / "best.ckpt", model, cfg, step + 1, v)
                if on_eval is not None:
                    on_eval(step + 1, rec)

    if best_step is None and last_rec is not None:
        warnings.warn(f"{select_metric} was never finite; best.ckpt is a copy of last.ckpt")
        shutil.copyfile(out / "last.ckpt", out / "best.ckpt")
        best_step, best_rec = last_rec["step"], last_rec
    summary = {
        "select_metric": select_metric,
        "mode": mode,
        "best_value": best,
        "best_step": best_step,
        "best": best_rec,
        "last": last_rec,
        "params": n_params,
        "sec": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"done. best {select_metric}={best}  step={best_step}  time={summary['sec']:.1f}s")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=None, help="override total steps")
    ap.add_argument("--dev", default=None, help="dev set directory (overrides train.dev.testset)")
    ap.add_argument("--select-metric", default=None, help="overrides train.select_metric")
    args = ap.parse_args(argv)

    cfg = load_train_config(args.config)
    tc = cfg["train"]
    if args.steps:
        tc["steps"] = args.steps
    if args.dev:
        tc.setdefault("dev", {})
        tc["dev"] = {**(tc["dev"] or {}), "testset": args.dev}
    if args.select_metric:
        tc["select_metric"] = args.select_metric
    return train(cfg, args.out)


if __name__ == "__main__":
    main()
