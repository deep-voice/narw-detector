"""narw-raven: build a Raven Intelligence model package of the detector.

    narw-raven --model MODEL_DIR --sample-rate 2000 --out OUT_DIR [--slots]

Cornell's Raven Intelligence runs a model on fixed-length audio segments and keeps scores per
segment: there is no time axis. It hands the model the file's own samples at the file's own rate,
without resampling. So a package works at exactly one sample rate, and its TorchScript model holds
the whole pipeline:

1. decimate to 2 kHz, with the filter narw-detect resamples with (rates above 2 kHz);
2. render the 60 s spectrogram and run the network;
3. decode events as narw-detect does: runs of at least 2 frames above the 0.4 floor;
4. score the segment from the frames of its events, or 0 when there is none.

The minute package (NARW_Upcall_<rate>Hz) has one label, scored with the highest event confidence
in the minute: its score reaches tau when narw-detect, reading that minute alone, would report a
detection in it. The slot package (--slots, NARW_Upcall_Slots_<rate>Hz) has six labels, one per
10 s slot of the minute, each scored with the highest event frame inside its slot. The highest of
the six is the minute package's score, so the two flag the same minutes; the slots also say where
in the minute the detections are.

Raven reads a package from its Models folder:

    NARW_Upcall_2000Hz.ravenmodel           the model configuration (JSON)
    NARW_Upcall_2000Hz/NARW_Upcall_2000Hz.pt   TorchScript, named after its folder
                       labels.txt  classes.csv  README.txt
"""
from __future__ import annotations

import argparse
import io
import json
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import firwin
from torch import Tensor, nn

from narw_detector.audio import SAMPLE_RATE
from narw_detector.events import EVENT_FLOOR, MIN_FRAMES
from narw_detector.model import SLOT_FRAMES, DualStreamSed, slot_lengths
from narw_detector.spectrogram import RenderSpec, render
from narw_detector.weights import load_model

SEGMENT_S = 60
SLOT_S = 10
LABEL = "upcall"


def decimation_filter(factor: int) -> np.ndarray:
    """resample_poly's anti-aliasing filter for up=1, down=factor: a Kaiser (beta 5) windowed
    sinc, cutoff at the new Nyquist, half-length 10 * factor. Factor 1 needs no filter."""
    if factor == 1:
        return np.ones(1)
    return firwin(20 * factor + 1, 1.0 / factor, window=("kaiser", 5.0))


def event_frames(probs: Tensor, floor: float = EVENT_FLOOR) -> Tensor:
    """(B, T) frame probabilities -> (B, T) the same, with 0 for every frame outside an event. An
    event is a run of at least 2 frames above floor, so a frame counts when it and a neighbour
    are."""
    assert MIN_FRAMES == 2, MIN_FRAMES
    above = probs > floor
    padded = F.pad(above.float(), (1, 1)) > 0
    keep = above & (padded[:, :-2] | padded[:, 2:])
    return torch.where(keep, probs, torch.zeros_like(probs))


def segment_score(probs: Tensor) -> Tensor:
    """(B, T) frame probabilities -> (B,) the highest peak of any event, 0 without one."""
    return event_frames(probs).amax(1)


def slot_scores(probs: Tensor, lengths: list[int]) -> Tensor:
    """(B, T) frame probabilities -> (B, S) the highest event frame in each slot, 0 without one.
    lengths are the slots' frame counts. Events are decoded over the whole segment first, so a
    call that crosses a slot boundary counts in each slot with its own frames there."""
    assert sum(lengths) == probs.shape[1], (lengths, probs.shape)
    return torch.stack([part.amax(1) for part in event_frames(probs).split(lengths, 1)], 1)


class MinuteScore(nn.Module):
    """Raw audio (B, 60 s at sample_rate) -> (B, 1) the segment's highest event confidence."""

    def __init__(self, net: DualStreamSed, spec: RenderSpec, sample_rate: int):
        super().__init__()
        assert sample_rate % spec.sample_rate == 0, (sample_rate, spec.sample_rate)
        self.net, self.spec = net, spec
        self.factor = sample_rate // spec.sample_rate
        fir = decimation_filter(self.factor)
        assert np.allclose(fir, fir[::-1]), "decimate correlates; the filter must be symmetric"
        self.half = len(fir) // 2
        # The filter cut into rows of `factor` taps, zero-padded at the end (see decimate).
        n_rows = -(-len(fir) // self.factor)
        rows = np.pad(fir, (0, n_rows * self.factor - len(fir))).reshape(n_rows, self.factor)
        self.register_buffer("fir_rows", torch.from_numpy(rows).float())

    def decimate(self, wav: Tensor) -> Tensor:
        """(B, N * factor) -> (B, N): resample_poly(x, 1, factor) on each segment.

        The padded signal is folded into rows of `factor` samples; output n is the sum, over q, of
        row n + q times filter row q. That is the strided FIR filter as a few small matrix
        products: MPS cannot run a 1-D convolution this long, and folding copies nothing per tap."""
        if self.factor == 1:
            return wav
        n = wav.shape[1] // self.factor
        folded = F.pad(wav, (self.half, self.half)).reshape(wav.shape[0], -1, self.factor)
        return torch.stack([folded[:, q:q + n] @ w for q, w in enumerate(self.fir_rows)]).sum(0)

    def frame_probs(self, wav: Tensor) -> Tensor:
        """(B, 60 s at sample_rate) -> (B, T') the network's frame probabilities."""
        return torch.sigmoid(self.net(render(self.decimate(wav), self.spec)))

    def forward(self, wav: Tensor) -> Tensor:
        return segment_score(self.frame_probs(wav))[:, None]


class SlotScores(MinuteScore):
    """Raw audio (B, 60 s at sample_rate) -> (B, 6) the highest event frame in each 10 s slot.
    The highest of the six is MinuteScore's score."""

    def forward(self, wav: Tensor) -> Tensor:
        probs = self.frame_probs(wav)
        # Plain ints: the tracer hands out shapes as tensors, and the slot lengths are fixed by
        # the segment length anyway.
        n_in, n_out = self.spec.n_frames(int(wav.shape[1]) // self.factor), int(probs.shape[1])
        return slot_scores(probs, slot_lengths(n_in, n_out, n_in // SLOT_FRAMES))


def trace(module: MinuteScore, sample_rate: int) -> torch.jit.ScriptModule:
    """TorchScript by tracing (Raven always sends whole segments), checked against the eager
    module on a batch of another size."""
    g = torch.Generator().manual_seed(0)
    n = SEGMENT_S * sample_rate
    with torch.no_grad():
        traced = torch.jit.trace(module, 0.01 * torch.randn(1, n, generator=g))
        check = 0.01 * torch.randn(3, n, generator=g)
        torch.testing.assert_close(traced(check), module(check), atol=1e-5, rtol=0)
    return traced


def save_without_debug_info(traced: torch.jit.ScriptModule, path: Path) -> None:
    """torch.jit.save, minus TorchScript's debug records: they only map the code back to source
    lines, and they hold the absolute source paths of the machine that built the package."""
    buf = io.BytesIO()
    torch.jit.save(traced, buf)
    with zipfile.ZipFile(buf) as src, zipfile.ZipFile(path, "w") as dst:
        for info in src.infolist():
            if not info.filename.endswith(".debug_pkl"):
                dst.writestr(info, src.read(info))


def package_name(sample_rate: int, slots: bool) -> str:
    return f"NARW_Upcall_Slots_{sample_rate}Hz" if slots else f"NARW_Upcall_{sample_rate}Hz"


def labels(slots: bool) -> list[str]:
    """One label for the minute, or one per 10 s slot named by its time in the segment."""
    if not slots:
        return [LABEL]
    return [f"{LABEL} {t}-{t + SLOT_S} s" for t in range(0, SEGMENT_S, SLOT_S)]


def ravenmodel_config(name: str, sample_rate: int, n_labels: int) -> dict:
    """The .ravenmodel JSON: raw audio in, one score per label per 60 s segment out, already a
    probability (activation NONE)."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    return {
        "name": name, "engine": "PYTORCH", "modelType": "SCORES",
        "modelDirectory": {"path": name}, "labelsFilePath": {"path": f"{name}/labels.txt"},
        "numLabels": n_labels, "headerLines": 0, "modelConfigVersion": 1.2,
        "creatorAppVersion": "1.1.2", "signatureKey": None, "primaryOutputTensor": "scores",
        "inputTensors": {"wav": {"dimensions": [-1, SEGMENT_S * sample_rate],
                                 "dataType": "FLOAT32", "audio": True, "value": None}},
        "outputTensors": {"scores": {"dimensions": [-1, n_labels], "dataType": "FLOAT32",
                                     "audio": False, "value": None}},
        "minSampleDuration": SEGMENT_S, "maxSampleDuration": SEGMENT_S,
        "minSampleRate": sample_rate, "maxSampleRate": sample_rate,
        "activationType": "NONE", "createdAt": now, "lastModifiedAt": now,
    }


MINUTE_ROWS = """\
Each row is one minute of audio. Its score is the highest confidence of any upcall detection
in that minute, or 0 when there is none."""

SLOT_ROWS = """\
Each row is one 10 s slot of a minute of audio. The row's times span the whole minute, and its
label names the slot: "upcall 20-30 s" runs from 20 to 30 s after the row's begin time. The
score is the highest probability any upcall detection reaches inside that slot, or 0 when there
is none. A call that crosses a slot boundary can score in both slots. The highest of a minute's
six scores is that minute's score in the one-label package."""


def readme(name: str, sample_rate: int, tau: float, slots: bool) -> str:
    label_files = ("the six labels, one per slot" if slots else f"the one label, {LABEL}")
    return f"""{name}: North Atlantic right whale upcall detector for Raven Intelligence
https://github.com/deep-voice/narw-detector (docs/raven.md)

Deep Voice Foundation. Trained on recordings and annotations from the NOAA Northeast Fisheries
Science Center (NEFSC) Passive Acoustics Branch. Funded by the National Fish and Wildlife
Foundation (NFWF).

{SLOT_ROWS if slots else MINUTE_ROWS}

1. Set the threshold in Raven's Run panel to {tau:.4f}, the model's operating point. Raven
   applies that one threshold and ignores classes.csv.
2. Use recordings at exactly {sample_rate} Hz. Raven does not resample, and at any other rate
   the scores are wrong.
3. Segments do not need to overlap: set the hop to 60 s, or the overlap to 0.

{name}.pt  TorchScript: raw audio in, one score per label per 60 s segment out.
labels.txt  {label_files}.
classes.csv  each label with the operating point.
"""


def build_package(model_dir: Path, sample_rate: int, out: Path, slots: bool = False) -> Path:
    """Write NAME.ravenmodel and the NAME/ folder into out; returns the folder. slots: one score
    per 10 s slot (six labels) instead of one per minute."""
    net, spec, tau = load_model(model_dir)
    name, names = package_name(sample_rate, slots), labels(slots)
    module = (SlotScores if slots else MinuteScore)(net, spec, sample_rate).eval()
    folder = Path(out) / name
    folder.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        # Raven loads TorchScript, so its deprecation notice does not apply; the tracer's
        # "treated as a constant" notices are the fixed segment length, as intended.
        warnings.filterwarnings("ignore", category=FutureWarning, module="torch.jit")
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        traced = trace(module, sample_rate)
        with torch.no_grad():
            n_out = traced(torch.zeros(1, SEGMENT_S * sample_rate)).shape[1]
        assert n_out == len(names), (n_out, names)
        save_without_debug_info(traced, folder / f"{name}.pt")
    (folder / "labels.txt").write_text("".join(f"{n}\n" for n in names))
    thresholds = "".join(f"{n},{tau:.4f}\n" for n in names)
    (folder / "classes.csv").write_text(f"class,threshold\n{thresholds}")
    (folder / "README.txt").write_text(readme(name, sample_rate, tau, slots))
    config = ravenmodel_config(name, sample_rate, len(names))
    (Path(out) / f"{name}.ravenmodel").write_text(json.dumps(config, indent=2) + "\n")
    return folder


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True, help="model folder (config.json)")
    p.add_argument("--sample-rate", type=int, required=True,
                   help="the sample rate of the recordings you will open in Raven: 2000 or a "
                        "multiple of it (8000, 16000, 48000, ...)")
    p.add_argument("--out", type=Path, required=True, help="folder to write the package into")
    p.add_argument("--slots", action="store_true",
                   help="six labels, one score per 10 s slot of each minute, instead of one "
                        "score per minute")
    return p


def main(argv: list[str] | None = None) -> None:
    p = build_parser()
    a = p.parse_args(argv)
    if a.sample_rate <= 0 or a.sample_rate % SAMPLE_RATE:
        p.error(f"--sample-rate {a.sample_rate}: must be a multiple of {SAMPLE_RATE}. Convert "
                f"the recordings to {SAMPLE_RATE} Hz first, or to a multiple of it.")
    folder = build_package(a.model, a.sample_rate, a.out, a.slots)
    print(f"Raven package: {folder.parent / (folder.name + '.ravenmodel')} and {folder}/")


if __name__ == "__main__":
    main()
