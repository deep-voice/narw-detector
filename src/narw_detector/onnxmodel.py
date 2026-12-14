"""narw-onnx: export the detector to ONNX, for the web app (web/).

    narw-onnx --model MODEL_DIR --out web/model/

Writes two files:

- OUT/narw_upcall.onnx: one 60 s window of 2 kHz audio in, (1, 120000) float32; the network's
  frame probabilities out, (1, 463).
- OUT/narw_upcall.json: what a runtime needs to turn those probabilities into narw-detect's
  detections: the window and hop, the event floor, tau, and each output frame's [start, end)
  time in the window (narw_detector.events.frame_times).

PyTorch's ONNX exporter cannot export torch.fft, so the graph computes the spectrogram's DFT as
a matrix product with a Hann-windowed cosine and sine basis instead (DftSpectrogram), after the
same framing and mean removal as render(). The network itself is the released DualStreamSed,
unchanged. The export is checked
against the PyTorch model (render, then the network) on random windows before it is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from narw_detector.audio import SAMPLE_RATE
from narw_detector.events import EVENT_FLOOR, MIN_FRAMES, frame_times
from narw_detector.model import DualStreamSed
from narw_detector.raven import HIGH_HZ, LOW_HZ
from narw_detector.scan import HOP_S, WINDOW_S
from narw_detector.spectrogram import DB_FLOOR, RenderSpec, render
from narw_detector.weights import load_model

ONNX_NAME, CONFIG_NAME = "narw_upcall.onnx", "narw_upcall.json"
OPSET = 18
TOLERANCE = 1e-4                    # largest |difference| in a frame probability we accept


class DftSpectrogram(nn.Module):
    """render() without torch.fft: (B, N) 2 kHz audio -> the model input (B, 1, F, T).

    Frames are cut by slicing (n_fft is a whole number of hops), each frame's mean is taken off,
    and one matrix product with a Hann-windowed cosine and sine basis gives the DFT of the band's
    rows: the same steps as stft_mag, in the same order."""

    def __init__(self, spec: RenderSpec):
        super().__init__()
        assert spec.n_fft % spec.hop == 0, (spec.n_fft, spec.hop)
        self.spec = spec
        n = spec.n_fft
        win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)            # periodic Hann
        k = np.arange(spec.band_rows().start, spec.band_rows().stop)[::-1]  # 500 Hz first
        phase = 2 * np.pi * np.outer(np.arange(n), k) / n
        basis = np.concatenate([np.cos(phase), -np.sin(phase)], 1) * win[:, None]   # (n, 2F)
        self.register_buffer("basis", torch.tensor(basis, dtype=torch.float32))
        self.scale = math.sqrt(1.0 / (spec.sample_rate * float((win ** 2).sum())))

    def frames(self, slots: Tensor) -> Tensor:
        """(B*S, n_slot) -> (B*S, t, n_fft): x.unfold(-1, n_fft, hop), by slicing."""
        s = self.spec
        t, per = s.frames_per_slot, s.n_fft // s.hop
        blocks = nn.functional.pad(slots, (0, (t + per - 1) * s.hop - s.n_slot))
        blocks = blocks.reshape(slots.shape[0], t + per - 1, s.hop)
        return torch.cat([blocks[:, i:i + t] for i in range(per)], dim=2)

    def forward(self, audio: Tensor) -> Tensor:
        s = self.spec
        b, n = audio.shape
        frames = self.frames(audio.reshape(b * (n // s.n_slot), s.n_slot))
        frames = frames - frames.mean(-1, keepdim=True)
        re, im = (frames @ self.basis).chunk(2, dim=-1)                     # (B*S, t, F)
        mag = (torch.sqrt(re * re + im * im) * self.scale).transpose(1, 2)  # (B*S, F, t)
        f, t = mag.shape[1], mag.shape[2]
        mag = mag.reshape(b, n // s.n_slot, f, t).permute(0, 2, 1, 3).reshape(b, f, -1)
        db = 20.0 * torch.log10(mag + DB_FLOOR)
        centred = db - db.mean((1, 2), keepdim=True)
        sd = torch.sqrt((centred * centred).mean((1, 2), keepdim=True))
        return (centred / (sd + 1e-5))[:, None]


class FrameProbs(nn.Module):
    """(B, 60 s of 2 kHz audio) -> (B, 463) frame probabilities, as narw-detect computes them."""

    def __init__(self, net: DualStreamSed, spec: RenderSpec):
        super().__init__()
        self.render, self.net = DftSpectrogram(spec), net

    def forward(self, wav: Tensor) -> Tensor:
        return torch.sigmoid(self.net(self.render(wav)))


def window_samples(spec: RenderSpec) -> int:
    return int(round(WINDOW_S * spec.sample_rate))


def reference_probs(net: DualStreamSed, spec: RenderSpec, wav: Tensor) -> Tensor:
    """What narw-detect computes for these windows (scan.window_probs)."""
    return torch.sigmoid(net(render(wav, spec)))


def check_windows(n_samples: int, seed: int = 0) -> Tensor:
    """Test windows: noise at a quiet and a loud level, with a 1 s 100 -> 200 Hz sweep in each."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(SAMPLE_RATE) / SAMPLE_RATE
    sweep = torch.sin(2 * math.pi * (100 * t + 50 * t ** 2))
    x = torch.stack([level * torch.randn(n_samples, generator=g) for level in (0.003, 0.1)])
    x[:, 30 * SAMPLE_RATE:31 * SAMPLE_RATE] += 0.05 * sweep
    return x


def export(net: DualStreamSed, spec: RenderSpec, path: Path) -> float:
    """Write the ONNX graph for one window; return the largest |difference| from PyTorch."""
    import onnxruntime as ort

    module = FrameProbs(net.eval(), spec).eval()
    n = window_samples(spec)
    with torch.no_grad(), warnings.catch_warnings():
        # The exporter warns that the traced shapes are constants: one window, as intended.
        warnings.simplefilter("ignore")
        torch.onnx.export(module, (torch.zeros(1, n),), str(path), input_names=["wav"],
                          output_names=["probs"], opset_version=OPSET, dynamo=False)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    worst = 0.0
    with torch.no_grad():
        for wav in check_windows(n):
            want = reference_probs(net, spec, wav[None]).numpy()
            got = session.run(None, {"wav": wav[None].numpy()})[0]
            assert got.shape == want.shape, (got.shape, want.shape)
            worst = max(worst, float(np.abs(got - want).max()))
    if worst > TOLERANCE:
        raise ValueError(f"{path}: the ONNX model's frame probabilities differ from PyTorch's by "
                         f"up to {worst:.2e} (more than {TOLERANCE})")
    return worst


def runtime_config(spec: RenderSpec, tau: float, n_out: int) -> dict:
    """narw_upcall.json, less the ONNX file's checksum."""
    n_in = spec.n_frames(window_samples(spec))
    t_lo, t_hi = frame_times(n_in, n_out, spec.slot_s)
    return {
        "sample_rate": spec.sample_rate, "window_s": WINDOW_S, "hop_s": HOP_S,
        "event_floor": EVENT_FLOOR, "min_frames": MIN_FRAMES, "tau": tau,
        "low_hz": LOW_HZ, "high_hz": HIGH_HZ,
        "frame_start_s": t_lo.tolist(), "frame_end_s": t_hi.tolist(),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True,
                   help="model folder holding weights.pt and config.json")
    p.add_argument("--out", type=Path, required=True, help="output folder")
    return p


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    net, spec, tau = load_model(a.model)
    a.out.mkdir(parents=True, exist_ok=True)
    onnx_path = a.out / ONNX_NAME
    worst = export(net, spec, onnx_path)
    with torch.no_grad():
        n_out = int(reference_probs(net, spec, torch.zeros(1, window_samples(spec))).shape[1])
    config = runtime_config(spec, tau, n_out) | {
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest()}
    (a.out / CONFIG_NAME).write_text(json.dumps(config) + "\n")
    print(f"{onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB) and {a.out / CONFIG_NAME}: "
          f"{n_out} frames per window, tau {tau:.4f}; largest difference from PyTorch "
          f"{worst:.1e}")


if __name__ == "__main__":
    main()
