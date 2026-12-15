"""train(): dev-set checkpoint selection, the test-split guard, the on_eval hook."""
import copy
import json

import pytest
import torch

from nbvoice import train
from nbvoice.config import load_yaml
from nbvoice.testset import write_testset

DATA = {"sources": {"type": "synthetic", "n_speakers": 6, "seed": 1}, "mix": {"seg_seconds": 0.5}}


def _cfg(**train_kw):
    return {
        "model": load_yaml("configs/model/tiny.yaml"),
        "data": copy.deepcopy(DATA),
        "train": {"steps": 6, "batch_size": 2, "lr": 1e-3, "warmup": 1, "num_workers": 0, "threads": 1,
                  "val_items": 2, "val_every": 2, "log_every": 1, **train_kw},
    }


@pytest.fixture(scope="module")
def devset(tmp_path_factory):
    d = tmp_path_factory.mktemp("devset")
    write_testset(DATA, d, n_per_condition=1, seconds=1.0, split="val")
    return d


def test_dev_selection_picks_best_dev_metric(tmp_path, devset):
    seen = []
    s = train.train(_cfg(dev={"testset": str(devset), "score": {"si_sdr": 1.0, "stoi": 10.0}}, select_metric="dev_si_sdr"),
                    tmp_path, on_eval=lambda step, rec: seen.append((step, rec)))
    assert [st for st, _ in seen] == [2, 4, 6]
    for _, rec in seen:
        assert {"dev_si_sdr", "dev_stoi", "dev_pesq_nb", "dev_A_si_sdr", "dev_C_stoi", "dev_score"} <= set(rec)
        assert rec["dev_score"] == pytest.approx(rec["dev_si_sdr"] + 10 * rec["dev_stoi"])
    best_step = max(seen, key=lambda x: x[1]["dev_si_sdr"])[0]
    assert s["best_step"] == best_step and s["select_metric"] == "dev_si_sdr" and s["mode"] == "max"
    assert torch.load(tmp_path / "best.ckpt", weights_only=False)["step"] == best_step
    assert json.loads((tmp_path / "summary.json").read_text())["best_step"] == best_step


def test_default_selection_without_dev_is_val_loss(tmp_path):
    s = train.train(_cfg(), tmp_path)
    assert s["select_metric"] == "val_loss" and s["mode"] == "min"
    assert (tmp_path / "best.ckpt").exists()


def test_test_split_dev_set_is_refused(tmp_path):
    ts = tmp_path / "ts"
    write_testset(DATA, ts, n_per_condition=1, seconds=0.5)  # default split: test
    with pytest.raises(ValueError, match="test split"):
        train.train(_cfg(dev={"testset": str(ts)}, select_metric="dev_si_sdr"), tmp_path / "run")


@pytest.mark.parametrize(
    "kw",
    [
        {"select_metric": "dev_si_sdr"},  # no dev set
        {"select_metric": "nope"},
        {"dev": {"testset": "x"}, "select_metric": "dev_score"},  # no weights
        {"dev": {"testset": "x", "score": {"mos": 1}}, "select_metric": "dev_score"},
    ],
)
def test_bad_selection_config_fails_before_training(tmp_path, kw):
    with pytest.raises((ValueError, FileNotFoundError)):
        train.train(_cfg(**kw), tmp_path)
    assert not (tmp_path / "log.jsonl").exists()


def test_on_eval_can_stop_training(tmp_path):
    class Stop(Exception):
        pass

    def stop_after_first(step, rec):
        raise Stop

    with pytest.raises(Stop):
        train.train(_cfg(), tmp_path, on_eval=stop_after_first)
    logs = [json.loads(line) for line in open(tmp_path / "log.jsonl")]
    assert max(r["step"] for r in logs if "val_loss" in r) == 2
