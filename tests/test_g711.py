import numpy as np
import pytest

from nbvoice.dsp.g711 import ulaw_decode, ulaw_encode


def test_known_values():
    assert ulaw_encode(np.array([0]))[0] == 0xFF
    assert ulaw_decode(np.array([0x00]))[0] == -32124
    assert ulaw_decode(np.array([0x80]))[0] == 32124
    assert ulaw_decode(np.array([0xFF]))[0] == 0
    assert ulaw_decode(np.array([0x7F]))[0] == 0


def test_roundtrip_codes():
    codes = np.arange(256, dtype=np.uint8)
    re = ulaw_encode(ulaw_decode(codes))
    mask = codes != 0x7F  # negative zero decodes to 0, which encodes as 0xFF
    np.testing.assert_array_equal(re[mask], codes[mask])


def test_quantisation_error_bounded():
    x = np.arange(-32768, 32768, 7)
    y = ulaw_decode(ulaw_encode(x)).astype(np.int64)
    err = np.abs(y - x)
    small = np.abs(x) < 256
    assert err[small].max() <= 16  # segment steps below 256 are 8 and 16 (16-bit domain)
    assert (err[~small] / np.abs(x[~small])).max() < 0.07  # ~3 % typical log-PCM error


def test_matches_audioop_reference():
    audioop = pytest.importorskip("audioop")
    x = np.arange(-32768, 32768, 3, dtype=np.int16)
    ref = np.frombuffer(audioop.lin2ulaw(x.tobytes(), 2), np.uint8)
    np.testing.assert_array_equal(ulaw_encode(x), ref)
    dec_ref = np.frombuffer(audioop.ulaw2lin(bytes(range(256)), 2), np.int16)
    np.testing.assert_array_equal(ulaw_decode(np.arange(256, dtype=np.uint8)), dec_ref)
