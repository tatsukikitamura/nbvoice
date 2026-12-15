import copy

import pytest
import torch

from nbvoice.config import load_yaml, model_config_from_dict
from nbvoice.models.gtcrn8k import GTCRN8k, count_parameters


def _model(name):
    torch.manual_seed(0)
    m = GTCRN8k(model_config_from_dict(load_yaml(f"configs/model/{name}.yaml")))
    for mod in m.modules():  # non-trivial BN statistics
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.normal_()
            mod.running_var.uniform_(0.5, 2.0)
    return m.eval()


@pytest.mark.parametrize("name,limit", [("tiny", 50_000), ("base", 500_000)])
def test_param_budget(name, limit):
    assert count_parameters(_model(name)) <= limit


@pytest.mark.parametrize("name", ["tiny", "base"])
def test_streaming_equals_offline(name):
    m = _model(name)
    x = torch.randn(1, 81, 30, 2)
    with torch.no_grad():
        ref, _, _ = m(x)
        st = m.init_states(1)
        outs = []
        for t in range(30):
            y, st, _ = m(x[:, :, t : t + 1], st)
            outs.append(y)
    assert torch.allclose(ref, torch.cat(outs, 2), atol=1e-4)


@pytest.mark.parametrize("name", ["tiny", "base"])
def test_causal_no_lookahead(name):
    m = _model(name)
    x = torch.randn(1, 81, 40, 2)
    x2 = x.clone()
    x2[:, :, 20:] = torch.randn_like(x2[:, :, 20:])
    with torch.no_grad():
        a, _, _ = m(x)
        b, _, _ = m(x2)
    assert torch.equal(a[:, :, :20], b[:, :, :20])
    assert not torch.allclose(a[:, :, 20:], b[:, :, 20:])


def test_waveform_causality_beyond_window():
    """Changing input after sample n must not change output before n - 80 (window lookahead only)."""
    m = _model("tiny")
    x = torch.randn(1, 8000)
    x2 = x.clone()
    n = 4000
    x2[:, n:] = torch.randn(1, 8000 - n)
    with torch.no_grad():
        a, _ = m.enhance(x)
        b, _ = m.enhance(x2)
    # aligned output at sample k uses frames up to the one ending at k+80 -> unchanged for k < n - 80
    assert torch.allclose(a[:, : n - 80], b[:, : n - 80], atol=1e-6)


@pytest.mark.parametrize("name", ["tiny", "base"])
def test_fused_grus_match_grouped(name):
    """Block-diagonal GRU fusion is exact: same output offline and in streaming."""
    m = _model(name)
    f = copy.deepcopy(m).fuse_grus()
    assert f.fuse_grus() is f  # idempotent
    n_gru = lambda mod: sum(isinstance(x, torch.nn.GRU) for x in mod.modules())  # noqa: E731
    assert n_gru(f) == n_gru(m) - 2 * len(m.dprnn)
    x = torch.randn(1, 81, 30, 2)
    with torch.no_grad():
        ref, _, _ = m(x)
        out, _, _ = f(x)
        st = f.init_states(1)
        outs = []
        for t in range(30):
            y, st, _ = f(x[:, :, t : t + 1], st)
            outs.append(y)
    assert torch.allclose(ref, out, atol=1e-5)
    assert torch.allclose(ref, torch.cat(outs, 2), atol=1e-4)


@pytest.mark.parametrize("name", ["tiny", "base"])
def test_fold_sfe_matches(name):
    """Folding SFE into a (1, 3) conv is exact: same output offline and in streaming,
    alone and together with GRU fusion."""
    m = _model(name)
    f = copy.deepcopy(m).fold_sfe()
    assert f.fold_sfe() is f  # idempotent
    assert all(b.pw1.kernel_size == (1, 3) for b in (*f.enc_gt, *f.dec_gt))
    assert count_parameters(f) == count_parameters(m)
    both = copy.deepcopy(m).optimize_for_inference()
    x = torch.randn(1, 81, 30, 2)
    with torch.no_grad():
        ref, _, _ = m(x)
        out, _, _ = f(x)
        out_both, _, _ = both(x)
        st = both.init_states(1)
        outs = []
        for t in range(30):
            y, st, _ = both(x[:, :, t : t + 1], st)
            outs.append(y)
    assert torch.allclose(ref, out, atol=1e-5)
    assert torch.allclose(ref, out_both, atol=1e-5)
    assert torch.allclose(ref, torch.cat(outs, 2), atol=1e-4)
