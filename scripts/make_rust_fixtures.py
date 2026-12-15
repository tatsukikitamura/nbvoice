"""Write test fixtures for the Rust runtime (rust/tests/data).

- tiny_random.onnx : tiny model, fixed random weights and BN statistics (not trained)
- tiny_random_fused.onnx : the same model with the inference rewrites applied (default export:
                          grouped GRUs fused, SFE folded)
- input.f32        : 1.03 s of synthetic speech + noise at 8 kHz, little-endian float32
- expected.f32     : output of nbvoice.infer_stream.OnnxStreamer.process(align=False), grouped model;
                     the fused model must give the same output
- g711_encode.u8   : mu-law code for every int16 value -32768..32767
"""
import copy
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nbvoice.config import load_yaml, model_config_from_dict  # noqa: E402
from nbvoice.data.synthetic import SyntheticSpeechSource  # noqa: E402
from nbvoice.dsp.g711 import ulaw_encode  # noqa: E402
from nbvoice.export_onnx import check_parity, export  # noqa: E402
from nbvoice.infer_stream import OnnxStreamer  # noqa: E402
from nbvoice.models.gtcrn8k import GTCRN8k  # noqa: E402

out = Path(__file__).resolve().parents[1] / "rust" / "tests" / "data"
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
m = GTCRN8k(model_config_from_dict(load_yaml(Path(__file__).resolve().parents[1] / "configs/model/tiny.yaml")))
for mod in m.modules():
    if isinstance(mod, torch.nn.BatchNorm2d):
        mod.running_mean.normal_(0, 0.1)
        mod.running_var.uniform_(0.5, 2.0)
m.eval()
export(m, str(out / "tiny_random.onnx"))
assert check_parity(m, str(out / "tiny_random.onnx")) < 1e-4
fused = copy.deepcopy(m).optimize_for_inference()
export(fused, str(out / "tiny_random_fused.onnx"))
assert check_parity(fused, str(out / "tiny_random_fused.onnx")) < 1e-4

rng = np.random.default_rng(0)
x, _ = SyntheticSpeechSource(1, 8000, 0).sample(rng, 8250)
x = (x + 0.02 * rng.standard_normal(len(x))).astype(np.float32)
y = OnnxStreamer(str(out / "tiny_random.onnx")).process(x, align=False)
y2 = OnnxStreamer(str(out / "tiny_random_fused.onnx")).process(x, align=False)
assert np.abs(y - y2).max() < 1e-5
x.astype("<f4").tofile(out / "input.f32")
y.astype("<f4").tofile(out / "expected.f32")
ulaw_encode(np.arange(-32768, 32768)).astype(np.uint8).tofile(out / "g711_encode.u8")
print("wrote", sorted(p.name for p in out.iterdir()))
