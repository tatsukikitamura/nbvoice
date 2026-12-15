"""Train a few steps on synthetic data, write a tiny test set, evaluate, export."""
import json

import yaml

from nbvoice import train
from nbvoice.evaluate import evaluate, make_enhancer
from nbvoice.export_onnx import check_parity, export
from nbvoice.testset import conditions, write_testset


def test_train_eval_export(tmp_path):
    cfg = {
        "model": "configs/model/tiny.yaml",
        "data": {"sources": {"type": "synthetic", "n_speakers": 6, "seed": 1}, "mix": {"seg_seconds": 0.5}},
        "train": {"steps": 4, "batch_size": 2, "lr": 1e-3, "warmup": 1, "num_workers": 0, "threads": 1,
                  "val_items": 2, "val_every": 4, "log_every": 1},
    }
    (tmp_path / "configs" / "train").mkdir(parents=True)
    p = tmp_path / "t.yaml"
    p.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "run"
    train.main(["--config", str(p), "--out", str(out)])
    assert (out / "best.ckpt").exists()
    logs = [json.loads(l) for l in open(out / "log.jsonl")]
    assert any("val_loss" in r for r in logs)

    ts = tmp_path / "testset"
    write_testset(cfg["data"], ts, n_per_condition=1, seconds=1.0)
    model = train.load_model(out / "best.ckpt")
    onnx_path = str(tmp_path / "m.onnx")
    export(model, onnx_path)
    assert check_parity(model, onnx_path, n_frames=50) < 1e-4
    enh, info = make_enhancer(f"onnx:{onnx_path}")
    r = evaluate(ts, enh)
    assert set(r["per_condition"]) == set(conditions())
    assert set(r["per_group"]) == {"A", "B", "C"}
    for m in r["per_condition"].values():
        assert m["n"] == 1
