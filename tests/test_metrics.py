import numpy as np
import pytest

from nbvoice.metrics import all_metrics, si_sdr


def test_si_sdr_known_value():
    rng = np.random.default_rng(0)
    s = rng.standard_normal(8000)
    n = rng.standard_normal(8000)
    n -= s * np.dot(n, s) / np.dot(s, s)  # orthogonal noise
    n *= np.linalg.norm(s) / np.linalg.norm(n) * 10 ** (-10 / 20)
    assert abs(si_sdr(s + n, s) - 10.0) < 0.05
    assert abs(si_sdr(3 * (s + n), s) - 10.0) < 0.05  # scale invariant


def test_pesq_stoi_on_identical_speechlike():
    pytest.importorskip("pesq")
    from nbvoice.data.synthetic import SyntheticSpeechSource

    x, _ = SyntheticSpeechSource(1, 8000, 0).sample(np.random.default_rng(0), 8000 * 3)
    m = all_metrics(x, x.copy())
    assert m["pesq_nb"] > 4.0 and m["stoi"] > 0.99
