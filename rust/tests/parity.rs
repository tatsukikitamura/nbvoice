//! Rust runtime vs. the Python reference (fixtures from scripts/make_rust_fixtures.py).

use nbvoice::{g711, model::Backend, stft::StreamingStft, Enhancer, HOP};
use realfft::num_complex::Complex32;
use std::path::PathBuf;

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

fn read_f32(name: &str) -> Vec<f32> {
    std::fs::read(data(name)).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn g711_encode_matches_python_for_every_int16() {
    let expected = std::fs::read(data("g711_encode.u8")).unwrap();
    for (i, &e) in expected.iter().enumerate() {
        let pcm = (i as i32 - 32768) as i16;
        assert_eq!(g711::encode(pcm), e, "pcm {pcm}");
    }
}

#[test]
fn g711_decode_known_values_and_roundtrip() {
    assert_eq!(g711::decode(0x00), -32124);
    assert_eq!(g711::decode(0x80), 32124);
    assert_eq!(g711::decode(0xFF), 0);
    assert_eq!(g711::decode(0x7F), 0);
    for c in 0..=255u8 {
        if c != 0x7F {
            assert_eq!(g711::encode(g711::decode(c)), c);
        }
    }
}

#[test]
fn stft_identity_is_delayed_by_80() {
    let mut st = StreamingStft::new(160, 80);
    let x: Vec<f32> = (0..80 * 40).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
    let mut spec = vec![Complex32::new(0.0, 0.0); st.n_bins()];
    let mut y = vec![0.0f32; x.len()];
    for (i, o) in x.chunks(80).zip(y.chunks_mut(80)) {
        st.analysis(i, &mut spec);
        st.synthesis(&mut spec, o);
    }
    assert_eq!(st.delay(), 80);
    assert!(max_abs_diff(&y[80..], &x[..x.len() - 80]) < 1e-5);
}

fn check_backend(backend: Backend) {
    // grouped-GRU export and the fused (default) export of the same model
    for model in ["tiny_random.onnx", "tiny_random_fused.onnx"] {
        check_model(backend, model);
    }
}

fn check_model(backend: Backend, model: &str) {
    let x = read_f32("input.f32");
    let expected = read_f32("expected.f32");
    let mut enh = Enhancer::from_onnx(data(model), backend).unwrap();
    let y = enh.process(&x, false).unwrap();
    let d = max_abs_diff(&y, &expected);
    assert!(d < 1e-4, "{backend:?} {model}: max abs diff {d}");
    // aligned output is the raw output shifted by the delay
    let ya = enh.process(&x, true).unwrap();
    assert!(max_abs_diff(&ya[..x.len() - 80], &y[80..]) < 1e-6);
    // frame API rejects wrong block sizes
    let mut out = [0.0f32; HOP];
    assert!(enh.process_frame(&[0.0; 79], &mut out).is_err());
}

#[cfg(feature = "tract")]
#[test]
fn tract_matches_python_onnxruntime() {
    check_backend(Backend::Tract);
}

#[cfg(feature = "ort")]
#[test]
fn ort_matches_python_onnxruntime() {
    // needs ORT_DYLIB_PATH pointing to libonnxruntime (see rust/README.md)
    if std::env::var("ORT_DYLIB_PATH").is_err() {
        eprintln!("skipped: ORT_DYLIB_PATH not set");
        return;
    }
    check_backend(Backend::Ort);
}
