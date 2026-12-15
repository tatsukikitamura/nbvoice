//! nbvoice-enhance: streaming enhancement of 8 kHz audio, 10 ms at a time.
//!
//!   nbvoice-enhance --model model.onnx --input call.wav  --output clean.wav
//!   nbvoice-enhance --model model.onnx --input call.ulaw --output clean.ulaw   # raw G.711 mu-law
//!   nbvoice-enhance --model model.onnx --bench 10                             # timing only
//!   options: --backend ort|tract   --align (remove the 80-sample output delay)

use anyhow::{bail, Context, Result};
use nbvoice::{g711, model::Backend, Enhancer, HOP, SAMPLE_RATE};
use std::time::Instant;

struct Args {
    model: String,
    input: Option<String>,
    output: Option<String>,
    backend: Backend,
    bench: Option<f64>,
    align: bool,
}

fn parse_args() -> Result<Args> {
    let mut a = Args { model: String::new(), input: None, output: None, backend: Backend::default(), bench: None, align: false };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut val = || it.next().with_context(|| format!("{k} needs a value"));
        match k.as_str() {
            "--model" => a.model = val()?,
            "--input" => a.input = Some(val()?),
            "--output" => a.output = Some(val()?),
            "--backend" => a.backend = val()?.parse()?,
            "--bench" => a.bench = Some(val()?.parse()?),
            "--align" => a.align = true,
            "-h" | "--help" => {
                println!("usage: nbvoice-enhance --model M.onnx (--input IN --output OUT | --bench SECONDS) [--backend ort|tract] [--align]");
                std::process::exit(0);
            }
            _ => bail!("unknown argument {k}"),
        }
    }
    if a.model.is_empty() {
        bail!("--model is required");
    }
    Ok(a)
}

fn is_ulaw(path: &str) -> bool {
    [".ulaw", ".pcmu", ".raw"].iter().any(|e| path.ends_with(e))
}

fn read_audio(path: &str) -> Result<Vec<f32>> {
    if is_ulaw(path) {
        return Ok(std::fs::read(path)?.into_iter().map(g711::decode_f32).collect());
    }
    let mut r = hound::WavReader::open(path).with_context(|| format!("opening {path}"))?;
    let spec = r.spec();
    if spec.sample_rate != SAMPLE_RATE {
        bail!("input must be 8 kHz (got {} Hz); this model does not resample", spec.sample_rate);
    }
    let ch = spec.channels as usize;
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u32 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>().map(|s| s.map(|v| v as f32 * scale)).collect::<Result<_, _>>()?
        }
    };
    Ok(samples.into_iter().step_by(ch).collect()) // first channel
}

fn write_audio(path: &str, y: &[f32]) -> Result<()> {
    if is_ulaw(path) {
        return Ok(std::fs::write(path, y.iter().map(|&v| g711::encode_f32(v)).collect::<Vec<u8>>())?);
    }
    let spec = hound::WavSpec { channels: 1, sample_rate: SAMPLE_RATE, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(path, spec)?;
    for &v in y {
        w.write_sample((v * 32768.0).round().clamp(-32768.0, 32767.0) as i16)?;
    }
    Ok(w.finalize()?)
}

fn main() -> Result<()> {
    let a = parse_args()?;
    let t_load = Instant::now();
    let mut enh = Enhancer::from_onnx(&a.model, a.backend)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    if let Some(seconds) = a.bench {
        // deterministic pseudo-noise input
        let n = (seconds * SAMPLE_RATE as f64) as usize / HOP * HOP;
        let mut s: u32 = 1;
        let x: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.1
            })
            .collect();
        let mut out = [0.0f32; HOP];
        for c in x.chunks(HOP).take(50) {
            enh.process_frame(c, &mut out)?; // warm-up
        }
        enh.reset();
        let mut times = Vec::with_capacity(n / HOP);
        for c in x.chunks(HOP) {
            let t = Instant::now();
            enh.process_frame(c, &mut out)?;
            times.push(t.elapsed().as_secs_f64());
        }
        let total: f64 = times.iter().sum();
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p99 = times[((times.len() as f64 * 0.99) as usize).min(times.len() - 1)];
        println!(
            "{{\"backend\": \"{:?}\", \"frames\": {}, \"rtf\": {:.5}, \"ms_per_10ms_frame_mean\": {:.4}, \"ms_per_10ms_frame_p99\": {:.4}, \"load_ms\": {:.1}}}",
            a.backend,
            times.len(),
            total / (times.len() as f64 * HOP as f64 / SAMPLE_RATE as f64),
            total / times.len() as f64 * 1e3,
            p99 * 1e3,
            load_ms
        );
        return Ok(());
    }

    let (input, output) = match (&a.input, &a.output) {
        (Some(i), Some(o)) => (i, o),
        _ => bail!("--input and --output are required (or use --bench)"),
    };
    let x = read_audio(input)?;
    let t = Instant::now();
    let y = enh.process(&x, a.align)?;
    let dt = t.elapsed().as_secs_f64();
    write_audio(output, &y)?;
    let secs = x.len() as f64 / SAMPLE_RATE as f64;
    println!(
        "{{\"backend\": \"{:?}\", \"seconds\": {:.3}, \"rtf\": {:.5}, \"output_delay_samples\": {}}}",
        a.backend,
        secs,
        dt / secs,
        if a.align { 0 } else { enh.delay() }
    );
    Ok(())
}
