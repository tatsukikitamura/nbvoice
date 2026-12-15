"""Export the streaming (one-frame-per-call) model to ONNX.

Graph:  inputs  spec (1, 81, 1, 2), state_0 ... state_{K-1}
        outputs enh  (1, 81, 1, 2), new_state_0 ... new_state_{K-1}
STFT / iSTFT stay outside the graph (nbvoice.dsp.stft.StreamingSTFT).

    python -m nbvoice.export_onnx --ckpt runs/smoke_tiny/best.ckpt --out runs/smoke_tiny/model.onnx
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .models.gtcrn8k import GTCRN8k, count_parameters


class StreamingWrapper(torch.nn.Module):
    def __init__(self, model: GTCRN8k):
        super().__init__()
        self.model = model

    def forward(self, spec, *states):
        enh, new_states, _ = self.model(spec, list(states))
        return (enh, *new_states)


def export(model: GTCRN8k, path: str, opset: int = 17) -> dict:
    # The exporter restores the wrapper's train/eval flag afterwards (recursively),
    # so the wrapper itself must be in eval mode or BatchNorm ends up in training mode.
    model.eval()
    wrapper = StreamingWrapper(model).eval()
    spec = torch.zeros(1, model.cfg.n_bins, 1, 2)
    states = model.init_states(1)
    in_names = ["spec"] + [f"state_{i}" for i in range(len(states))]
    out_names = ["enh"] + [f"new_state_{i}" for i in range(len(states))]
    with torch.no_grad():
        torch.onnx.export(
            wrapper, (spec, *states), path, input_names=in_names, output_names=out_names, opset_version=opset, dynamo=False
        )
    model.eval()
    return {"n_states": len(states), "state_shapes": [list(s.shape) for s in states]}


def check_parity(model: GTCRN8k, path: str, n_frames: int = 200, seed: int = 0) -> float:
    """Max abs difference between ONNX frame-by-frame and PyTorch offline output."""
    import onnxruntime as ort

    model.eval()
    g = torch.Generator().manual_seed(seed)
    spec = torch.randn(1, model.cfg.n_bins, n_frames, 2, generator=g) * 0.1
    with torch.no_grad():
        ref, _, _ = model(spec)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    states = [s.numpy() for s in model.init_states(1)]
    outs = []
    for t in range(n_frames):
        feeds = {"spec": spec[:, :, t : t + 1].numpy()}
        feeds.update({f"state_{i}": s for i, s in enumerate(states)})
        res = sess.run(None, feeds)
        outs.append(res[0])
        states = res[1:]
    onnx_out = np.concatenate(outs, axis=2)
    return float(np.abs(onnx_out - ref.numpy()).max())


def main(argv=None):
    from .train import load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument(
        "--no-fuse",
        action="store_true",
        help="export the training-time graph (default: apply the exact inference rewrites: fuse grouped GRUs, fold SFE)",
    )
    args = ap.parse_args(argv)
    model = load_model(args.ckpt)
    n_params = count_parameters(model)  # before fusing: the zero blocks are not parameters
    if not args.no_fuse:
        model.optimize_for_inference()
    info = export(model, args.out, args.opset)
    diff = check_parity(model, args.out)
    import os

    info.update(params=n_params, inference_rewrites=not args.no_fuse, onnx_bytes=os.path.getsize(args.out), parity_max_abs_diff=diff)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
