"""Streaming inference with onnxruntime, 10 ms (80 samples) per call.

    python -m nbvoice.infer_stream --model model.onnx --input in.wav --output out.wav
    python -m nbvoice.infer_stream --model model.onnx --input in.ulaw --output out.ulaw   # raw G.711 mu-law

Output is delayed by 80 samples (10 ms) relative to the input by construction;
with the 10 ms block buffer the algorithmic latency is 20 ms.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import soundfile as sf

from .dsp.g711 import ulaw_decode, ulaw_encode
from .dsp.stft import StreamingSTFT


class OnnxStreamer:
    def __init__(self, model_path: str, threads: int = 1, n_fft: int = 160, hop: int = 80):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        self.state_inputs = [i for i in self.sess.get_inputs() if i.name.startswith("state_")]
        self.hop = hop
        self.stft = StreamingSTFT(n_fft, hop)
        self.reset()

    def reset(self):
        self.stft.reset()
        self.states = {i.name: np.zeros(i.shape, np.float32) for i in self.state_inputs}

    @property
    def delay(self) -> int:
        return self.stft.delay

    def process_block(self, block: np.ndarray) -> np.ndarray:
        spec = self.stft.analysis(block)
        x = np.stack([spec.real, spec.imag], axis=-1).astype(np.float32)[None, :, None, :]
        res = self.sess.run(None, {"spec": x, **self.states})
        for i, name in enumerate(self.states):
            self.states[name] = res[1 + i]
        e = res[0][0, :, 0]
        return self.stft.synthesis(e[:, 0] + 1j * e[:, 1])

    def process(self, wav: np.ndarray, align: bool = True) -> np.ndarray:
        """Whole signal, block by block. align=True removes the fixed 80-sample delay."""
        self.reset()
        n = len(wav)
        pad = self.delay if align else 0
        total = -(-(n + pad) // self.hop) * self.hop
        x = np.zeros(total, np.float32)
        x[:n] = wav
        out = np.concatenate([self.process_block(x[i : i + self.hop]) for i in range(0, total, self.hop)])
        return out[pad : pad + n] if align else out[:n]


def measure_rtf(streamer: OnnxStreamer, seconds: float = 10.0, fs: int = 8000, seed: int = 0) -> dict:
    x = np.random.default_rng(seed).standard_normal(int(seconds * fs)).astype(np.float32) * 0.05
    streamer.reset()
    for i in range(0, 50 * streamer.hop, streamer.hop):  # warm-up
        streamer.process_block(x[i : i + streamer.hop])
    streamer.reset()
    times = []
    for i in range(0, len(x) - streamer.hop + 1, streamer.hop):
        t = time.perf_counter()
        streamer.process_block(x[i : i + streamer.hop])
        times.append(time.perf_counter() - t)
    times = np.array(times)
    frame_sec = streamer.hop / fs
    return {
        "rtf": float(times.sum() / (len(times) * frame_sec)),
        "ms_per_10ms_frame_mean": float(times.mean() * 1e3),
        "ms_per_10ms_frame_p99": float(np.percentile(times, 99) * 1e3),
        "frames": int(len(times)),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args(argv)

    if args.input.endswith((".ulaw", ".raw", ".pcmu")):
        wav = ulaw_decode(np.fromfile(args.input, np.uint8)).astype(np.float32) / 32768.0
        fs = 8000
    else:
        wav, fs = sf.read(args.input, dtype="float32", always_2d=True)
        wav = wav[:, 0]
    if fs != 8000:
        raise SystemExit(f"input must be 8 kHz (got {fs}); this model does not resample")
    st = OnnxStreamer(args.model, args.threads)
    t = time.perf_counter()
    out = st.process(wav, align=False)
    dt = time.perf_counter() - t
    if args.output.endswith((".ulaw", ".raw", ".pcmu")):
        ulaw_encode(np.clip(np.round(out * 32768), -32768, 32767)).tofile(args.output)
    else:
        sf.write(args.output, out, 8000, subtype="PCM_16")
    print(json.dumps({"seconds": len(wav) / 8000, "rtf": dt / (len(wav) / 8000), "output_delay_samples": st.delay}))


if __name__ == "__main__":
    main()
