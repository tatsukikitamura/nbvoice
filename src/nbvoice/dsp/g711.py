"""ITU-T G.711 mu-law encoder / decoder, written from the Recommendation.

Operates on 16-bit linear PCM (int16 range): 14-bit magnitude, 8 segments of
16 steps, bias 33 (132 in the 16-bit domain), and the transmitted byte is
bit-inverted, as in G.711.
"""

from __future__ import annotations

import numpy as np

_BIAS = 0x84  # 16-bit domain bias (decoder)
_BIAS14 = 0x21  # 14-bit domain bias (encoder)
_CLIP14 = 8159


def _build_decode_table() -> np.ndarray:
    table = np.zeros(256, np.int16)
    for code in range(256):
        u = ~code & 0xFF
        sign = u & 0x80
        exponent = (u >> 4) & 0x07
        mantissa = u & 0x0F
        magnitude = (((mantissa << 3) + _BIAS) << exponent) - _BIAS
        table[code] = -magnitude if sign else magnitude
    return table


_DECODE = _build_decode_table()


def ulaw_encode(pcm: np.ndarray) -> np.ndarray:
    """int16-range samples (any int/float dtype) -> uint8 mu-law codes.

    Works on the 14-bit magnitude (x >> 2, arithmetic shift, then sign removed),
    bias 33, clip 8159, as in the widely used Sun reference implementation
    (identical to Python's audioop.lin2ulaw, checked in tests/test_g711.py).
    """
    x = np.clip(np.asarray(pcm).astype(np.int32), -32768, 32767) >> 2
    neg = x < 0
    mag = np.minimum(np.where(neg, -x, x), _CLIP14) + _BIAS14
    seg = np.clip(np.floor(np.log2(np.maximum(mag, 1))).astype(np.int32) - 5, 0, 7)
    code = (seg << 4) | ((mag >> (seg + 1)) & 0x0F)
    code = np.where(mag > 0x1FFF, 0x7F, code)  # beyond the last segment -> max code
    return (code ^ np.where(neg, 0x7F, 0xFF)).astype(np.uint8)


def ulaw_decode(code: np.ndarray) -> np.ndarray:
    """uint8 mu-law codes -> int16 samples."""
    return _DECODE[np.asarray(code, dtype=np.uint8)]


def ulaw_roundtrip_float(x: np.ndarray) -> np.ndarray:
    """float in [-1, 1) -> encode/decode -> float. Values are scaled by 32768."""
    pcm = np.clip(np.round(x * 32768.0), -32768, 32767)
    return ulaw_decode(ulaw_encode(pcm)).astype(np.float32) / 32768.0
