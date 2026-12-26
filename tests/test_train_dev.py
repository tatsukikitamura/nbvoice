"""train(): dev-set checkpoint selection, the test-split guard, the on_eval hook."""
import copy
import json

import pytest
import torch

from nbvoice import train
from nbvoice.config import apply_overrides, load_yaml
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


# ---- long runs: EMA, resume, non-finite gradients ---------------------------


def test_ema_averages_and_is_what_gets_saved(tmp_path):
    train.train(_cfg(ema_decay=0.9), tmp_path)
    ck = torch.load(tmp_path / "last.ckpt", weights_only=False)
    k = "dprnn.0.inter_fc.weight"
    assert not torch.equal(ck["state_dict"][k], ck["train_state"]["model"][k])
    assert ck["train_state"]["ema_n"] == 6
    m = train.load_model(tmp_path / "last.ckpt")
    assert torch.equal(m.state_dict()[k], ck["state_dict"][k])


def test_ema_update_rule():
    m = torch.nn.BatchNorm1d(1)
    ema = train.EMA(m, 0.5)
    with torch.no_grad():
        m.weight.fill_(11.0)
        m.num_batches_tracked.fill_(7)
    ema.update(m)  # first decay is (1 + 0) / (10 + 0) = 0.1: 0.1 * 1 + 0.9 * 11
    assert ema.model.weight.item() == pytest.approx(10.0)
    assert ema.model.num_batches_tracked.item() == 7


class _Interrupt(Exception):
    pass


@pytest.mark.parametrize("ema", [0, 0.9])
def test_resume_continues_an_interrupted_run(tmp_path, ema):
    def stop(step, rec):
        if step == 4:
            raise _Interrupt

    cfg = _cfg(ema_decay=ema)
    with pytest.raises(_Interrupt):
        train.train(cfg, tmp_path, on_eval=stop)
    before = torch.load(tmp_path / "last.ckpt", weights_only=False)
    seen = []
    s = train.train(cfg, tmp_path, on_eval=lambda step, rec: seen.append(step), resume=True)
    assert before["step"] == 4 and seen == [6] and s["last"]["step"] == 6
    logged = [json.loads(line) for line in open(tmp_path / "log.jsonl")]
    assert [r["step"] for r in logged if "lr" in r] == list(range(6))
    # a better earlier checkpoint survives the resume
    vals = {r["step"]: r["val_loss"] for r in logged if "val_loss" in r}
    assert s["best_step"] == min(vals, key=vals.get)
    after = torch.load(tmp_path / "last.ckpt", weights_only=False)["train_state"]["opt"]["state"][0]["step"]
    assert int(after) == 6  # optimiser state was restored, not restarted
    # resuming a finished run changes nothing
    assert train.train(cfg, tmp_path, resume=True)["best_step"] == s["best_step"]


def test_resume_refuses_changed_selection(tmp_path):
    train.train(_cfg(), tmp_path)
    with pytest.raises(ValueError, match="select_metric"):
        train.train(_cfg(select_metric="val_sisdr_out"), tmp_path, resume=True)


def test_non_finite_gradient_step_is_skipped(tmp_path, monkeypatch):
    real, calls = train.Loss.forward, []

    def flaky(self, est, batch, aux=None, bands=None):
        loss, parts = real(self, est, batch, aux, bands)
        if aux is not None:
            calls.append(1)
            if len(calls) == 3:
                loss = loss * float("nan")
        return loss, parts

    monkeypatch.setattr(train.Loss, "forward", flaky)
    s = train.train(_cfg(ema_decay=0.9), tmp_path)
    assert s["skipped"] == 1
    assert all(torch.isfinite(v).all() for v in train.load_model(tmp_path / "last.ckpt").state_dict().values())


def test_overrides():
    cfg = {"train": {"seed": 0, "loss": {"w_sisdr": 1.0}}}
    apply_overrides(cfg, ["train.seed=3", "train.loss.w_sisdr=0.3", "train.dev={testset: x}"])
    assert cfg == {"train": {"seed": 3, "loss": {"w_sisdr": 0.3}, "dev": {"testset": "x"}}}
    for bad in ("train.seed", "train.los.w_sisdr=1"):
        with pytest.raises(ValueError):
            apply_overrides(cfg, [bad])
