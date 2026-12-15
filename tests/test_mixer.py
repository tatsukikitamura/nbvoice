import numpy as np
import pytest

from nbvoice.data.datasets import build_mixer
from nbvoice.dsp.filters import active_rms
from nbvoice.dsp.packet_loss import apply_packet_loss, gilbert_elliott_mask

SYN = {"sources": {"type": "synthetic", "n_speakers": 10, "seed": 3}, "mix": {"seg_seconds": 1.0}}
CLEAN = dict(p_rir_primary=0, p_rir_interferer=0, p_bandpass=0, p_codec=0, p_packet_loss=0, p_interferer_partial=0)


def test_output_is_8k_and_aligned():
    m = build_mixer(SYN, "train", force=dict(CLEAN, p_interferer=1, p_noise=1, sir_db=10, snr_db=10))
    d = m(np.random.default_rng(0))
    for k in ("noisy", "clean", "interferer", "noise"):
        assert d[k].shape == (8000,) and d[k].dtype == np.float32
    # without codec / loss the input is exactly the sum of the components
    np.testing.assert_allclose(d["noisy"], d["clean"] + d["interferer"] + d["noise"], atol=1e-4)


def test_sir_snr_are_respected():
    m = build_mixer(SYN, "train", force=dict(CLEAN, p_interferer=1, p_noise=1, sir_db=12, snr_db=7))
    m.cfg.fs = m.cfg.fs_src  # measure before resampling-induced changes
    d = m(np.random.default_rng(1))
    fs = m.cfg.fs
    sir = 20 * np.log10(active_rms(d["clean"], fs) / active_rms(d["interferer"], fs))
    snr = 20 * np.log10(active_rms(d["clean"], fs) / active_rms(d["noise"], fs))
    assert abs(sir - 12) < 0.5 and abs(snr - 7) < 0.5


def test_interferer_ratio_follows_config():
    cfg = {"sources": SYN["sources"], "mix": {"seg_seconds": 0.5, "p_interferer": 0.6}}
    m = build_mixer(cfg, "train")
    rng = np.random.default_rng(2)
    frac = np.mean([np.abs(m(rng)["interferer"]).max() > 0 for _ in range(300)])
    assert 0.52 < frac < 0.68


def test_interferer_ratio_configurable_zero():
    cfg = {"sources": SYN["sources"], "mix": {"seg_seconds": 0.5, "p_interferer": 0.0}}
    m = build_mixer(cfg, "train")
    rng = np.random.default_rng(3)
    assert all(np.abs(m(rng)["interferer"]).max() == 0 for _ in range(20))


def test_codec_applied_only_to_input():
    m = build_mixer(SYN, "train", force=dict(CLEAN, p_interferer=0, p_noise=0, p_codec=1))
    d = m(np.random.default_rng(4))
    diff = d["noisy"] - d["clean"]
    assert np.abs(diff).max() > 0  # quantisation noise present
    assert 10 * np.log10(np.sum(d["clean"] ** 2) / np.sum(diff**2)) > 20  # but small (mu-law SQNR)


def test_packet_loss_rate():
    rng = np.random.default_rng(5)
    lost = gilbert_elliott_mask(20000, 0.1, 2.0, rng)
    assert abs(lost.mean() - 0.1) < 0.02
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, lost.astype(int), 0])))[::2]
    assert 1.6 < runs.mean() < 2.4


@pytest.mark.parametrize("plc", ["zero", "repeat", "pitch"])
def test_packet_loss_modes(plc):
    x = np.sin(2 * np.pi * 200 * np.arange(8000) / 8000).astype(np.float32)
    lost = np.zeros(50, bool)
    lost[10] = True
    y, _ = apply_packet_loss(x, 8000, 0.0, 20.0, plc=plc, lost=lost)
    seg = y[1600:1760]
    np.testing.assert_array_equal(y[:1600], x[:1600])
    if plc == "zero":
        assert np.all(seg == 0)
    else:
        assert np.abs(seg).max() > 0.3
