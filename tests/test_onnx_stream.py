import copy

import numpy as np
import pytest
import torch

pytest.importorskip("onnxruntime")
onnx = pytest.importorskip("onnx")

from nbvoice.config import load_yaml, model_config_from_dict  # noqa: E402
from nbvoice.export_onnx import check_parity, export  # noqa: E402
from nbvoice.infer_stream import OnnxStreamer, measure_rtf  # noqa: E402
from nbvoice.models.gtcrn8k import GTCRN8k  # noqa: E402


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    m = GTCRN8k(model_config_from_dict(load_yaml("configs/model/tiny.yaml")))
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.normal_()
            mod.running_var.uniform_(0.5, 2.0)
    m.eval()
    path = str(tmp_path_factory.mktemp("onnx") / "m.onnx")
    export(m, path)
    return m, path


def test_onnx_frame_by_frame_matches_pytorch(exported):
    m, path = exported
    assert check_parity(m, path, n_frames=100) < 1e-4


def test_streaming_waveform_matches_offline(exported):
    m, path = exported
    x = (np.random.default_rng(0).standard_normal(8000 + 13) * 0.1).astype(np.float32)
    with torch.no_grad():
        ref, _ = m.enhance(torch.from_numpy(x)[None])
    y = OnnxStreamer(path).process(x, align=True)
    np.testing.assert_allclose(y, ref[0].numpy(), atol=1e-4)


def test_stream_output_delay_is_80_samples(exported):
    _, path = exported
    st = OnnxStreamer(path)
    x = (np.random.default_rng(1).standard_normal(4000) * 0.1).astype(np.float32)
    raw = st.process(x, align=False)
    aligned = st.process(x, align=True)
    np.testing.assert_allclose(raw[80:], aligned[:-80], atol=1e-6)


def test_realtime_on_cpu(exported):
    _, path = exported
    r = measure_rtf(OnnxStreamer(path, threads=1), seconds=3.0)
    assert r["rtf"] < 1.0


def test_fused_export_matches_grouped_pytorch(exported, tmp_path):
    """The default export (GRUs fused, SFE folded) matches the training-time model."""
    m, _ = exported
    f = copy.deepcopy(m).optimize_for_inference()
    path = str(tmp_path / "fused.onnx")
    export(f, path)
    assert check_parity(f, path, n_frames=100) < 1e-4
    # and against the original (unfused) model, through the streaming waveform path
    x = np.random.default_rng(1).standard_normal(8000).astype(np.float32) * 0.1
    a = OnnxStreamer(path).process(x, align=True)
    with torch.no_grad():
        b = m.enhance(torch.from_numpy(x)[None])[0][0].numpy()
    assert np.abs(a - b).max() < 1e-4
    n_pad = lambda p: [n.op_type for n in onnx.load(p).graph.node].count("Pad")  # noqa: E731
    assert n_pad(path) < n_pad(exported[1])  # the SFE pads are gone
