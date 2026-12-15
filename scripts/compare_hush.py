"""Run nbvoice and Hush on the same test set and write a comparison table.

Hush runs as 8 kHz -> 16 kHz -> Hush -> 8 kHz (polyphase resampling).
Every number in the output is measured in this run; anything not measured is
written as "not measured".

    python scripts/compare_hush.py --testset data/testset_synth \
        --onnx runs/smoke_base/model.onnx --ckpt runs/smoke_base/best.ckpt \
        --hush-dir external/hush --out results/compare_synth.json
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: E402

from nbvoice.evaluate import ci_markdown, diff_markdown, evaluate, make_enhancer, to_markdown  # noqa: E402


class Timed:
    def __init__(self, fn):
        self.fn, self.t, self.sec = fn, 0.0, 0.0

    def __call__(self, x):
        t = time.perf_counter()
        y = self.fn(x)
        self.t += time.perf_counter() - t
        self.sec += len(x) / 8000
        return y

    @property
    def rtf(self):
        return self.t / self.sec if self.sec else None


def fmt(v, f="{:.4f}"):
    return "not measured" if v is None else (f.format(v) if isinstance(v, float) else str(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--ckpt", default=None, help="also time the PyTorch whole-file call (same footing as Hush)")
    ap.add_argument("--hush-dir", default="external/hush")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    torch.set_num_threads(1)

    systems = {"noisy": "noisy", "nbvoice (ONNX streaming)": f"onnx:{a.onnx}", "Hush": f"hush:{a.hush_dir}"}
    results, table = {}, []
    for label, spec in systems.items():
        enh, info = make_enhancer(spec)
        timed = Timed(enh)
        r = evaluate(a.testset, timed, a.limit)
        row = {"system": label, "params": info.get("params"), "size_bytes": None, "rtf_stream_1thr": None, "rtf_file_1thr": None}
        if spec.startswith("onnx:"):
            row.update(size_bytes=info["onnx_bytes"], rtf_stream_1thr=info["rtf"], ms_per_frame=info["ms_per_10ms_frame_mean"])
            row["rtf_file_1thr"] = timed.rtf  # ONNX, frame by frame over the whole test set
        if spec.startswith("hush:"):
            h = enh.__self__
            row.update(size_bytes=os.path.getsize(Path(a.hush_dir) / "model_best.ckpt"), size_note="PyTorch checkpoint", **h.rtf())
            row["rtf_file_1thr"] = h.rtf()["rtf_with_resampling"]
        r["info"] = {**info, **row}
        results[label] = r
        if label != "noisy":
            table.append(row)
    if a.ckpt:
        enh, info = make_enhancer(f"ckpt:{a.ckpt}")
        timed = Timed(enh)
        evaluate(a.testset, timed, a.limit, n_boot=0)
        for row in table:
            if row["system"].startswith("nbvoice"):
                row["rtf_file_pytorch_1thr"] = timed.rtf
    env = {"cpu": platform.processor() or platform.machine(), "python": platform.python_version(), "torch": torch.__version__, "threads": 1}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"env": env, "systems": table, "results": results}, open(a.out, "w"), indent=1, default=str)

    lines = [
        "| system | params | model file (bytes) | RTF streaming 10 ms frames | RTF whole-file PyTorch | RTF whole-file incl. resampling |",
        "|---|---|---|---|---|---|",
    ]
    for row in table:
        lines.append(
            f"| {row['system']} | {fmt(row['params'])} | {fmt(row['size_bytes'])} | {fmt(row.get('rtf_stream_1thr'))} | "
            f"{fmt(row.get('rtf_file_pytorch_1thr') if row['system'].startswith('nbvoice') else row.get('rtf_model_only'))} | "
            f"{fmt(row.get('rtf_with_resampling')) if row['system'] == 'Hush' else 'n/a (no resampling)'} |"
        )
    nb = "nbvoice (ONNX streaming)"
    md = "\n\n".join(
        [
            "\n".join(lines),
            to_markdown(results),
            ci_markdown(results),
            diff_markdown(results[nb], results["Hush"], nb, "Hush"),
            diff_markdown(results[nb], results["noisy"], nb, "noisy"),
            f"env: {json.dumps(env)}",
        ]
    ) + "\n"
    Path(a.out).with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
