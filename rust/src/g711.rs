//! ITU-T G.711 mu-law, bit-exact with the Python implementation (nbvoice.dsp.g711),
//! which matches the Sun reference implementation / CPython audioop.

const BIAS14: i32 = 0x21;
const CLIP14: i32 = 8159;

/// 16-bit linear PCM -> mu-law code.
pub fn encode(pcm: i16) -> u8 {
    let x = (pcm as i32) >> 2;
    let (mag, mask) = if x < 0 { (-x, 0x7F) } else { (x, 0xFF) };
    let mag = mag.min(CLIP14) + BIAS14;
    if mag > 0x1FFF {
        return (0x7F ^ mask) as u8;
    }
    let msb = 31 - (mag as u32).leading_zeros() as i32;
    let seg = (msb - 5).clamp(0, 7);
    let code = (seg << 4) | ((mag >> (seg + 1)) & 0x0F);
    (code ^ mask) as u8
}

/// mu-law code -> 16-bit linear PCM.
pub fn decode(code: u8) -> i16 {
    let u = !code;
    let exponent = ((u >> 4) & 0x07) as i32;
    let mantissa = (u & 0x0F) as i32;
    let magnitude = (((mantissa << 3) + 0x84) << exponent) - 0x84;
    if u & 0x80 != 0 {
        -magnitude as i16
    } else {
        magnitude as i16
    }
}

/// float in [-1, 1) -> code (scaled by 32768, rounded, clipped).
pub fn encode_f32(x: f32) -> u8 {
    encode((x * 32768.0).round().clamp(-32768.0, 32767.0) as i16)
}

/// code -> float in [-1, 1).
pub fn decode_f32(code: u8) -> f32 {
    decode(code) as f32 / 32768.0
}
