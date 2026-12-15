//! ONNX model with explicit recurrent state.
//!
//! Graph contract (see nbvoice.export_onnx):
//!   inputs  spec (1, F, 1, 2), state_0 .. state_{K-1}
//!   outputs enh  (1, F, 1, 2), new_state_0 .. new_state_{K-1}
//!
//! Two backends, chosen with Cargo features: `ort` (ONNX Runtime loaded at run
//! time from ORT_DYLIB_PATH; default, and the faster one in our measurements) and
//! `tract` (pure Rust, no native library). `Backend` selects one at load time
//! when both are compiled in.

use anyhow::Result;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Tract,
    Ort,
}

impl std::str::FromStr for Backend {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "tract" => Ok(Backend::Tract),
            "ort" => Ok(Backend::Ort),
            _ => anyhow::bail!("unknown backend {s:?} (tract | ort)"),
        }
    }
}

impl Default for Backend {
    fn default() -> Self {
        if cfg!(feature = "ort") {
            Backend::Ort
        } else {
            Backend::Tract
        }
    }
}

pub trait StepModel {
    fn n_bins(&self) -> usize;
    fn reset(&mut self);
    /// `spec_ri`: interleaved (re, im) per bin, length 2 * n_bins; overwritten with the output.
    fn step(&mut self, spec_ri: &mut [f32]) -> Result<()>;
}

pub fn load(path: impl AsRef<Path>, backend: Backend) -> Result<Box<dyn StepModel + Send>> {
    match backend {
        #[cfg(feature = "tract")]
        Backend::Tract => Ok(Box::new(tract_backend::TractModel::load(path.as_ref())?)),
        #[cfg(feature = "ort")]
        Backend::Ort => Ok(Box::new(ort_backend::OrtModel::load(path.as_ref())?)),
        #[allow(unreachable_patterns)]
        b => anyhow::bail!("backend {b:?} not compiled in (enable the Cargo feature)"),
    }
}

fn check_names(names: &[String]) -> Result<()> {
    if names.first().map(String::as_str) != Some("spec") {
        anyhow::bail!("first input must be 'spec', got {:?}", names.first());
    }
    for (i, n) in names.iter().enumerate().skip(1) {
        if n != &format!("state_{}", i - 1) {
            anyhow::bail!("unexpected input order: {names:?}");
        }
    }
    Ok(())
}

#[cfg(feature = "tract")]
mod tract_backend {
    use super::{check_names, StepModel};
    use anyhow::{anyhow, bail, Context, Result};
    use std::path::Path;
    use tract_onnx::prelude::*;

    pub struct TractModel {
        // A fresh execution state is spawned for every frame: reusing one
        // `TypedSimpleState` across runs carries hidden op state (seen in the GRU
        // scan bodies) into the next frame and breaks parity with onnxruntime.
        plan: std::sync::Arc<TypedRunnableModel>,
        n_bins: usize,
        state_shapes: Vec<Vec<usize>>,
        states: Vec<TValue>,
    }

    impl TractModel {
        pub fn load(path: &Path) -> Result<Self> {
            let typed = tract_onnx::onnx()
                .model_for_path(path)
                .with_context(|| format!("loading {}", path.display()))?
                .into_typed()?;
            let mut shapes = Vec::new();
            let mut names = Vec::new();
            for (i, outlet) in typed.input_outlets()?.iter().enumerate() {
                names.push(typed.node(outlet.node).name.clone());
                let fact = typed.input_fact(i)?;
                let shape = fact
                    .shape
                    .as_concrete()
                    .ok_or_else(|| anyhow!("input {i} has a symbolic shape"))?
                    .to_vec();
                shapes.push(shape);
            }
            check_names(&names)?;
            let n_bins = shapes[0][1];
            let state_shapes = shapes[1..].to_vec();
            let plan = typed.into_optimized()?.into_runnable()?;
            let mut m = Self { plan, n_bins, state_shapes, states: Vec::new() };
            m.reset();
            if m.states.is_empty() {
                bail!("model has no state inputs");
            }
            Ok(m)
        }
    }

    impl StepModel for TractModel {
        fn n_bins(&self) -> usize {
            self.n_bins
        }

        fn reset(&mut self) {
            self.states = self
                .state_shapes
                .iter()
                .map(|s| Tensor::zero::<f32>(s).expect("zero tensor").into_tvalue())
                .collect();
        }

        fn step(&mut self, spec_ri: &mut [f32]) -> Result<()> {
            let spec = Tensor::from_shape(&[1, self.n_bins, 1, 2], spec_ri)?;
            let mut inputs: TVec<TValue> = tvec![spec.into_tvalue()];
            inputs.extend(self.states.drain(..));
            let mut out = self.plan.run(inputs)?;
            let new_states: Vec<TValue> = out.drain(1..).collect();
            if new_states.len() != self.state_shapes.len() {
                bail!("model returned {} states, expected {}", new_states.len(), self.state_shapes.len());
            }
            self.states = new_states;
            spec_ri.copy_from_slice(out[0].try_as_plain_ram()?.as_slice::<f32>()?);
            Ok(())
        }
    }
}

#[cfg(feature = "ort")]
mod ort_backend {
    use super::{check_names, StepModel};
    use anyhow::{anyhow, Context, Result};
    use ort::session::{builder::GraphOptimizationLevel, Session};
    use ort::environment::Environment;
    use ort::value::{Tensor, ValueType};
    use std::path::Path;
    use std::sync::Mutex;

    pub struct OrtModel {
        session: Session,
        _env: Environment,
        n_bins: usize,
        state_shapes: Vec<Vec<usize>>,
        states: Vec<Vec<f32>>,
        input_names: Vec<String>,
    }

    /// ONNX Runtime allows one environment per process: create it once and share it
    /// between all models (sessions) loaded in this process.
    fn shared_env() -> Result<Environment> {
        static ENV: Mutex<Option<Environment>> = Mutex::new(None);
        let mut guard = ENV.lock().map_err(|_| anyhow!("ort environment lock poisoned"))?;
        if let Some(env) = guard.as_ref() {
            return Ok(env.clone());
        }
        // With the `load-dynamic` feature, ort locates libonnxruntime via ORT_DYLIB_PATH.
        let env = ort::init()
            .with_name("nbvoice")
            .build()
            .map_err(|e| anyhow!("{e} (is ORT_DYLIB_PATH set to libonnxruntime?)"))?;
        *guard = Some(env.clone());
        Ok(env)
    }

    impl OrtModel {
        pub fn load(path: &Path) -> Result<Self> {
            let env = shared_env()?;
            let session = Session::builder(&env)
                .map_err(|e| anyhow!("{e}"))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow!("{e}"))?
                .with_intra_threads(1)
                .map_err(|e| anyhow!("{e}"))?
                .with_inter_threads(1)
                .map_err(|e| anyhow!("{e}"))?
                .commit_from_file(path)
                .map_err(|e| anyhow!("{e}"))
                .with_context(|| format!("loading {}", path.display()))?;
            let mut names = Vec::new();
            let mut shapes = Vec::new();
            for input in session.inputs() {
                names.push(input.name().to_string());
                match input.dtype() {
                    ValueType::Tensor { shape, .. } => {
                        shapes.push(shape.iter().map(|&d| d as usize).collect::<Vec<_>>())
                    }
                    other => anyhow::bail!("input {} is not a tensor: {other:?}", input.name()),
                }
            }
            check_names(&names)?;
            let n_bins = shapes[0][1];
            let state_shapes = shapes[1..].to_vec();
            let mut m = Self { session, _env: env, n_bins, state_shapes, states: Vec::new(), input_names: names };
            m.reset();
            Ok(m)
        }
    }

    impl StepModel for OrtModel {
        fn n_bins(&self) -> usize {
            self.n_bins
        }

        fn reset(&mut self) {
            self.states = self.state_shapes.iter().map(|s| vec![0.0; s.iter().product()]).collect();
        }

        fn step(&mut self, spec_ri: &mut [f32]) -> Result<()> {
            let mut inputs: Vec<(String, ort::value::DynValue)> = Vec::with_capacity(1 + self.states.len());
            let spec = Tensor::from_array((vec![1i64, self.n_bins as i64, 1, 2], spec_ri.to_vec()))
                .map_err(|e| anyhow!("{e}"))?;
            inputs.push((self.input_names[0].clone(), spec.into_dyn()));
            for (i, (s, shape)) in self.states.iter_mut().zip(&self.state_shapes).enumerate() {
                let dims: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
                let t = Tensor::from_array((dims, std::mem::take(s))).map_err(|e| anyhow!("{e}"))?;
                inputs.push((self.input_names[1 + i].clone(), t.into_dyn()));
            }
            let outputs = self.session.run(inputs).map_err(|e| anyhow!("{e}"))?;
            let (_, enh) = outputs[0].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
            spec_ri.copy_from_slice(enh);
            for i in 0..self.states.len() {
                let (_, v) = outputs[1 + i].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
                self.states[i] = v.to_vec();
            }
            Ok(())
        }
    }
}
