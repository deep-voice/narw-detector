"""narw-onnx: the spectrogram without torch.fft, and the exported model against PyTorch."""
import json

import numpy as np
import onnxruntime as ort
import torch

from narw_detector import onnxmodel
from narw_detector.model import DualStreamSed
from narw_detector.spectrogram import RenderSpec, render
from narw_detector.weights import save_model


def test_dft_spectrogram_cuts_the_frames_unfold_cuts():
    spec = RenderSpec()
    x = torch.randn(12, spec.n_slot)
    frames = onnxmodel.DftSpectrogram(spec).frames(x)
    assert torch.equal(frames, x.unfold(-1, spec.n_fft, spec.hop))


def test_dft_spectrogram_matches_render():
    spec = RenderSpec()
    x = onnxmodel.check_windows(120_000)
    with torch.no_grad():
        want, got = render(x, spec), onnxmodel.DftSpectrogram(spec)(x)
    assert got.shape == want.shape == (2, 1, 65, 1854)
    torch.testing.assert_close(got, want, atol=1e-3, rtol=0)


def test_narw_onnx_writes_a_model_that_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    model_dir = save_model(tmp_path / "model", DualStreamSed(width=32), 32, RenderSpec(), tau=0.55)
    # main() raises if the ONNX model's probabilities differ from PyTorch's by more than 1e-4
    assert onnxmodel.main(["--model", str(model_dir), "--out", str(tmp_path / "web")]) is None
    session = ort.InferenceSession(str(tmp_path / "web" / "narw_upcall.onnx"))
    assert session.run(None, {"wav": np.zeros((1, 120_000), np.float32)})[0].shape == (1, 463)
    config = json.loads((tmp_path / "web" / "narw_upcall.json").read_text())
    assert config["tau"] == 0.55 and config["window_s"] == 60 and config["hop_s"] == 30
    assert len(config["frame_start_s"]) == len(config["frame_end_s"]) == 463
    assert config["frame_start_s"][0] == 0 and config["frame_end_s"][-1] == 60
