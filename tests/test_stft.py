import numpy as np
import torch

from nbvoice.dsp.stft import StreamingSTFT, istft, stft


def test_offline_perfect_reconstruction():
    x = torch.randn(2, 8000 + 37)
    y = istft(stft(x), length=x.shape[-1])
    assert torch.allclose(x, y, atol=1e-5)


def test_streaming_identity_has_exact_delay_80():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(80 * 50).astype(np.float32)
    st = StreamingSTFT()
    y = np.concatenate([st.synthesis(st.analysis(x[i : i + 80])) for i in range(0, len(x), 80)])
    assert st.delay == 80
    np.testing.assert_allclose(y[80:], x[:-80], atol=1e-5)


def test_streaming_matches_offline_spectrum():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(80 * 20).astype(np.float32)
    st = StreamingSTFT()
    s_stream = np.stack([st.analysis(x[i : i + 80]) for i in range(0, len(x), 80)], axis=1)
    s_off = stft(torch.from_numpy(x)[None])[0].numpy()[:, : s_stream.shape[1]]
    np.testing.assert_allclose(s_stream, s_off, atol=1e-4)


def test_algorithmic_latency_is_20ms():
    # buffering one 10 ms block + 80-sample synthesis delay = 160 samples at 8 kHz
    st = StreamingSTFT()
    assert (st.hop + st.delay) / 8000 * 1000 == 20.0
