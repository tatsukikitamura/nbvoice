"""Training entry point.

    python -m nbvoice.train --config configs/train/smoke.yaml --out runs/smoke
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import load_train_config, model_config_from_dict, model_config_to_dict
from .data.datasets import MixDataset, build_mixer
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=None, help="override total steps")
    args = ap.parse_args(argv)

    cfg = load_train_config(args.config)
    tc = cfg["train"]
    if args.steps:
        tc["steps"] = args.steps
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(tc.get("seed", 0))
    torch.set_num_threads(tc.get("threads", 4))

    model = GTCRN8k(model_config_from_dict(cfg["model"]))
    n_params = count_parameters(model)
    print(f"params (inference): {n_params}  incl. aux head: {count_parameters(model, True)}")

    data_cfg = cfg["data"]
    bs, steps = tc["batch_size"], tc["steps"]
    train_ds = MixDataset(build_mixer(data_cfg, "train"), n_items=bs * steps, seed=tc.get("seed", 0))
    val_ds = MixDataset(build_mixer(data_cfg, "val"), n_items=tc.get("val_items", 64), seed=1234, fixed=True)
    nw = tc.get("num_workers", 2)
    train_dl = DataLoader(train_ds, batch_size=bs, num_workers=nw, persistent_workers=nw > 0, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=bs, num_workers=nw)

    loss_fn = Loss(**tc.get("loss", {}))
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc.get("weight_decay", 0.01))
    log = open(out / "log.jsonl", "a")
    best = float("inf")
    t0 = time.time()
    model.train()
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
            rec = {"step": step, "lr": opt.param_groups[0]["lr"], "sec": round(time.time() - t0, 1), **parts}
            print(json.dumps(rec))
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if (step + 1) % tc.get("val_every", 200) == 0 or step + 1 == steps:
            v = validate(model, val_dl, loss_fn)
            rec = {"step": step + 1, **v}
            print(json.dumps(rec))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            save_ckpt(out / "last.ckpt", model, cfg, step + 1, v)
            if v["val_loss"] < best:
                best = v["val_loss"]
                save_ckpt(out / "best.ckpt", model, cfg, step + 1, v)
    print(f"done. best val_loss={best:.4f}  time={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
