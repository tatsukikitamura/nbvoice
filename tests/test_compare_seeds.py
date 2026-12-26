import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("compare_seeds", Path(__file__).parents[1] / "scripts" / "compare_seeds.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)


def _write(path, v):
    json.dump({"x": {"items": {"A_noise": {"pesq_nb": v, "stoi": v, "si_sdr": v}}}}, open(path, "w"))
    return path


def test_seed_mean_is_per_item(tmp_path):
    a, b = _write(tmp_path / "a.json", [1.0, 2.0]), _write(tmp_path / "b.json", [3.0, 6.0])
    m = cs.seed_mean([cs.load_items(a), cs.load_items(b)])
    assert m["A_noise"]["pesq_nb"] == [2.0, 4.0]
    cs.main(["--system", f"p={a},{b}", "--system", f"q={a}", "--diff", "p,q", "--out", str(tmp_path / "o.md")])
    assert "| overall | +1.50" in (tmp_path / "o.md").read_text()


def test_different_test_sets_are_rejected(tmp_path):
    a, b = _write(tmp_path / "a.json", [1.0, 2.0]), _write(tmp_path / "b.json", [3.0])
    with pytest.raises(SystemExit):
        cs.seed_mean([cs.load_items(a), cs.load_items(b)])
