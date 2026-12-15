import math

import numpy as np
import pytest

from nbvoice.evaluate import diff_markdown, paired_diff, summarize


def _items(seed=0, n=50, shift=0.0):
    rng = np.random.default_rng(seed)
    return {
        "A_x": {"pesq_nb": list(2.0 + shift + 0.3 * rng.standard_normal(n)), "stoi": list(0.9 + 0.01 * rng.standard_normal(n))},
        "A_y": {"pesq_nb": list(2.5 + shift + 0.3 * rng.standard_normal(n)), "stoi": list(0.8 + 0.01 * rng.standard_normal(n))},
        "B_z": {"pesq_nb": list(1.5 + shift + 0.3 * rng.standard_normal(n)), "stoi": list(0.7 + 0.01 * rng.standard_normal(n))},
    }


def test_group_and_overall_are_unweighted_means():
    s = summarize(_items(), n_boot=0)
    pc, pg = s["per_condition"], s["per_group"]
    assert pg["A"]["pesq_nb"] == pytest.approx((pc["A_x"]["pesq_nb"] + pc["A_y"]["pesq_nb"]) / 2)
    assert pg["B"]["pesq_nb"] == pytest.approx(pc["B_z"]["pesq_nb"])
    # overall weights groups equally, not conditions
    assert s["overall"]["pesq_nb"] == pytest.approx((pg["A"]["pesq_nb"] + pg["B"]["pesq_nb"]) / 2)
    assert "pesq_nb_ci95" not in pc["A_x"]


def test_ci_brackets_mean_and_shrinks_with_n():
    small = summarize(_items(n=20), n_boot=1000)
    large = summarize(_items(n=500), n_boot=1000)
    for s in (small, large):
        for m in [*s["per_condition"].values(), *s["per_group"].values(), s["overall"]]:
            lo, hi = m["pesq_nb_ci95"]
            assert lo <= m["pesq_nb"] <= hi
    w = lambda s: s["overall"]["pesq_nb_ci95"][1] - s["overall"]["pesq_nb_ci95"][0]  # noqa: E731
    assert w(large) < w(small) / 2
    # 0.3 std per item, 3 conditions, n=500 -> overall width is a few hundredths
    assert w(large) < 0.06


def test_bootstrap_is_deterministic():
    a = summarize(_items(), n_boot=500, seed=3)
    b = summarize(_items(), n_boot=500, seed=3)
    assert a["overall"]["pesq_nb_ci95"] == b["overall"]["pesq_nb_ci95"]


def test_nan_items_are_ignored_and_counted():
    it = _items(n=10)
    it["A_x"]["pesq_nb"][0] = math.nan
    s = summarize(it, n_boot=200)
    assert s["per_condition"]["A_x"]["pesq_nb_nan"] == 1
    assert math.isfinite(s["per_condition"]["A_x"]["pesq_nb"])
    assert all(math.isfinite(v) for v in s["overall"]["pesq_nb_ci95"])


def test_paired_diff_detects_small_shift_that_unpaired_cis_miss():
    base = _items(seed=1, n=30)
    rng = np.random.default_rng(9)
    # per-item improvement of 0.08 +- 0.05: small next to the 0.3 spread between items
    shifted = {
        c: {k: [v + (0.08 + 0.05 * rng.standard_normal() if k == "pesq_nb" else 0.0) for v in vals] for k, vals in d.items()}
        for c, d in base.items()
    }
    ra, rb = summarize(shifted, 1000), summarize(base, 1000)
    # unpaired intervals overlap ...
    assert ra["overall"]["pesq_nb_ci95"][0] < rb["overall"]["pesq_nb_ci95"][1]
    # ... but the paired difference is clearly above 0
    d = paired_diff(ra, rb, 1000)
    assert d["overall"]["pesq_nb"] == pytest.approx(0.08, abs=0.02)
    lo, hi = d["overall"]["pesq_nb_ci95"]
    assert 0.04 < lo < d["overall"]["pesq_nb"] < hi < 0.12
    md = diff_markdown(ra, rb, "a", "b", 1000)
    assert "| overall | +0.08" in md and "*" in md.splitlines()[-1]


def test_paired_diff_of_identical_systems_is_zero():
    r = summarize(_items(), 300)
    d = paired_diff(r, r, 300)
    assert d["overall"]["pesq_nb"] == 0.0
    assert d["overall"]["pesq_nb_ci95"] == [0.0, 0.0]


def test_paired_diff_rejects_mismatched_sets():
    a = summarize(_items(n=10), 0)
    b = summarize(_items(n=12), 0)
    with pytest.raises(ValueError):
        paired_diff(a, b, 10)
