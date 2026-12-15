//! Streaming STFT / iSTFT, 50 % overlap with sqrt-Hann windows (same framing as
//! nbvoice.dsp.stft.StreamingSTFT). Output is delayed by n_fft - hop samples.

use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::sync::Arc;

pub struct StreamingStft {
    n_fft: usize,
    hop: usize,
    win: Vec<f32>,
    in_buf: Vec<f32>,
    ola: Vec<f32>,
    frame: Vec<f32>,
    fwd: Arc<dyn RealToComplex<f32>>,
    inv: Arc<dyn ComplexToReal<f32>>,
    fwd_scratch: Vec<Complex32>,
    inv_scratch: Vec<Complex32>,
}

impl StreamingStft {
    pub fn new(n_fft: usize, hop: usize) -> Self {
        assert_eq!(n_fft, 2 * hop, "50 % overlap expected");
        let mut planner = RealFftPlanner::<f32>::new();
        let fwd = planner.plan_fft_forward(n_fft);
        let inv = planner.plan_fft_inverse(n_fft);
        // periodic sqrt-Hann, computed in f64 and cast, like numpy
        let win = (0..n_fft)
            .map(|n| {
                let c = (2.0 * std::f64::consts::PI * n as f64 / n_fft as f64).cos();
                (0.5 - 0.5 * c).sqrt() as f32
            })
            .collect();
        let fwd_scratch = fwd.make_scratch_vec();
        let inv_scratch = inv.make_scratch_vec();
        Self {
            n_fft,
            hop,
            win,
            in_buf: vec![0.0; n_fft - hop],
            ola: vec![0.0; n_fft - hop],
            frame: vec![0.0; n_fft],
            fwd,
            inv,
            fwd_scratch,
            inv_scratch,
        }
    }

    pub fn n_bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    /// Samples of delay between input and output (n_fft - hop).
    pub fn delay(&self) -> usize {
        self.n_fft - self.hop
    }

    pub fn reset(&mut self) {
        self.in_buf.fill(0.0);
        self.ola.fill(0.0);
    }

    /// `block`: `hop` new samples. `spec`: `n_bins` output bins.
    pub fn analysis(&mut self, block: &[f32], spec: &mut [Complex32]) {
        let keep = self.n_fft - self.hop;
        self.frame[..keep].copy_from_slice(&self.in_buf);
        self.frame[keep..].copy_from_slice(block);
        self.in_buf.copy_from_slice(&self.frame[self.hop..]);
        for (s, w) in self.frame.iter_mut().zip(&self.win) {
            *s *= w;
        }
        self.fwd
            .process_with_scratch(&mut self.frame, spec, &mut self.fwd_scratch)
            .expect("forward FFT");
    }

    /// `spec` is modified: the DC and Nyquist imaginary parts are zeroed
    /// (numpy's irfft ignores them too). Writes `hop` samples to `out`.
    pub fn synthesis(&mut self, spec: &mut [Complex32], out: &mut [f32]) {
        let n = spec.len();
        spec[0].im = 0.0;
        spec[n - 1].im = 0.0;
        self.inv
            .process_with_scratch(spec, &mut self.frame, &mut self.inv_scratch)
            .expect("inverse FFT");
        let scale = 1.0 / self.n_fft as f32;
        for (s, w) in self.frame.iter_mut().zip(&self.win) {
            *s *= w * scale;
        }
        for i in 0..self.hop {
            out[i] = self.ola[i] + self.frame[i];
        }
        self.ola.copy_from_slice(&self.frame[self.hop..]);
    }
}
