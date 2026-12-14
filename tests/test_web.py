"""The web app's pipeline (web/pipeline.js), run in Node, against the package's own.

Each WAV file is read, resampled to 2 kHz, scanned, decoded and written as a selection table by
both. The network is replaced on both sides by the same stand-in (see web/tests/
check_pipeline.mjs), so everything but the model is compared; tests/test_onnxmodel.py covers the
model."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from conftest import recording
from narw_detector.audio import SAMPLE_RATE, read_2k, window
from narw_detector.events import merge, window_events
from narw_detector.onnxmodel import runtime_config
from narw_detector.raven import write_selection_table
from narw_detector.scan import WINDOW_S, detections, window_starts
from narw_detector.spectrogram import RenderSpec

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")
CHECK = Path(__file__).parents[1] / "web" / "tests" / "check_pipeline.mjs"
N_OUT, FRAME_SPAN = 463, 259                    # the network's frames per 60 s window
TAU = 0.5


def stand_in(win: np.ndarray) -> np.ndarray:
    """check_pipeline.mjs's stand-in model: min(1, 10 * the peak |sample| of each frame's span)."""
    peaks = np.abs(win[:N_OUT * FRAME_SPAN]).reshape(N_OUT, FRAME_SPAN).max(1)
    return np.minimum(1.0, 10.0 * peaks.astype(np.float64)).astype(np.float32)


def python_table(path: Path, out: Path) -> str:
    """scan.scan_events with the stand-in in place of the network, then the table."""
    x = read_2k(path)
    n = int(WINDOW_S * SAMPLE_RATE)
    n_in = RenderSpec().n_frames(n)
    events = []
    for s in window_starts(len(x)):
        probs = stand_in(window(x, int(s * SAMPLE_RATE), n))
        events += [(s + a, s + b, c) for a, b, c in window_events(probs, n_in)]
    write_selection_table(out, detections(merge(events), TAU))
    return out.read_text()


@pytest.mark.parametrize(("sr", "subtype", "channels", "seconds", "calls"), [
    (2000, "PCM_16", 1, 150, [29.5, 59.7, 90.2, 140.0]),
    (48_000, "PCM_24", 2, 70, [10.0, 62.0]),
    (44_100, "FLOAT", 1, 65, [30.0]),
    (8000, "PCM_U8", 1, 61, [20.0]),
    (96_000, "PCM_32", 1, 40, [5.0]),
    (16_000, "DOUBLE", 1, 61, [45.0]),
])
def test_web_pipeline_matches_the_package(tmp_path, sr, subtype, channels, seconds, calls):
    x = recording(seconds, calls, sr=sr)
    if channels == 2:
        x = np.stack([x, recording(seconds, [], sr=sr, seed=1)], 1)
    wav = tmp_path / "rec.wav"
    sf.write(str(wav), x, sr, subtype=subtype)
    config = tmp_path / "narw_upcall.json"
    config.write_text(json.dumps(runtime_config(RenderSpec(), TAU, N_OUT)))
    r = subprocess.run([NODE, str(CHECK), str(config), str(wav), str(tmp_path / "js")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

    js = np.fromfile(tmp_path / "js" / "signal_2k.f32", dtype="<f4")
    py = read_2k(wav)
    assert js.shape == py.shape, (js.shape, py.shape)
    np.testing.assert_allclose(js, py, rtol=0, atol=1e-7)
    want = python_table(wav, tmp_path / "py.txt")
    assert len(want.splitlines()) > 1, "the stand-in should detect the calls"
    assert (tmp_path / "js" / "table.txt").read_text() == want
