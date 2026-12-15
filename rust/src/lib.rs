//! nbvoice runtime: streaming speech enhancement for 8 kHz telephone audio.
//!
//! One call per 10 ms block (80 samples). The output is delayed by 80 samples
//! (10 ms); with the block buffer the algorithmic latency is 20 ms.
//!
//! ```no_run
//! use nbvoice::{Enhancer, model::Backend};
//! let mut enh = Enhancer::from_onnx("model.onnx", Backend::default()).unwrap();
//! let input = [0.0f32; 80];
//! let mut output = [0.0f32; 80];
//! enh.process_frame(&input, &mut output).unwrap();
//! ```

pub mod g711;
pub mod model;
pub mod stft;

use anyhow::{bail, Result};
use realfft::num_complex::Complex32;
use std::path::Path;

pub const SAMPLE_RATE: u32 = 8000;
pub const HOP: usize = 80;
pub const N_FFT: usize = 160;

pub struct Enhancer {
    stft: stft::StreamingStft,
    model: Box<dyn model::StepModel + Send>,
    spec: Vec<Complex32>,
    spec_ri: Vec<f32>,
}

impl Enhancer {
    pub fn from_onnx(path: impl AsRef<Path>, backend: model::Backend) -> Result<Self> {
        let model = model::load(path, backend)?;
        let stft = stft::StreamingStft::new(N_FFT, HOP);
        if model.n_bins() != stft.n_bins() {
            bail!("model expects {} bins, STFT gives {}", model.n_bins(), stft.n_bins());
        }
        let n = stft.n_bins();
        Ok(Self { stft, model, spec: vec![Complex32::new(0.0, 0.0); n], spec_ri: vec![0.0; 2 * n] })
    }

    /// Output delay in samples (80).
    pub fn delay(&self) -> usize {
        self.stft.delay()
    }

    pub fn reset(&mut self) {
        self.stft.reset();
        self.model.reset();
    }

    /// Process one 10 ms block: `input` and `output` are `HOP` (80) samples, float in [-1, 1).
    pub fn process_frame(&mut self, input: &[f32], output: &mut [f32]) -> Result<()> {
        if input.len() != HOP || output.len() != HOP {
            bail!("blocks must be {HOP} samples");
        }
        self.stft.analysis(input, &mut self.spec);
        for (i, c) in self.spec.iter().enumerate() {
            self.spec_ri[2 * i] = c.re;
            self.spec_ri[2 * i + 1] = c.im;
        }
        self.model.step(&mut self.spec_ri)?;
        for (i, c) in self.spec.iter_mut().enumerate() {
            *c = Complex32::new(self.spec_ri[2 * i], self.spec_ri[2 * i + 1]);
        }
        self.stft.synthesis(&mut self.spec, output);
        Ok(())
    }

    /// Process a whole signal block by block (state is reset first).
    /// `align = true` removes the fixed 80-sample delay by padding the end with zeros.
    pub fn process(&mut self, x: &[f32], align: bool) -> Result<Vec<f32>> {
        self.reset();
        let pad = if align { self.delay() } else { 0 };
        let total = (x.len() + pad).div_ceil(HOP) * HOP;
        let mut input = vec![0.0f32; total];
        input[..x.len()].copy_from_slice(x);
        let mut out = vec![0.0f32; total];
        for (i, o) in input.chunks(HOP).zip(out.chunks_mut(HOP)) {
            self.process_frame(i, o)?;
        }
        Ok(out[pad..pad + x.len()].to_vec())
    }
}
