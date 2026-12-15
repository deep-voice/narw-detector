"""The web app's pipeline (web/src/engine/pipeline.js), run in Node, against the package's own.

Each WAV, FLAC or AIFF file is read, resampled to 2 kHz, scanned, decoded and written as a
selection table and a Raven Workbench table by both. The network is replaced on both sides by the
same stand-in (see web/tests/check_pipeline.mjs), so everything but the model is compared;
tests/test_onnxmodel.py covers the model."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from conftest import recording
from narw_detector.audio import SAMPLE_RATE, read_2k, sounding_channel, window
from narw_detector.events import merge, window_events
from narw_detector.onnxmodel import runtime_config
from narw_detector.raven import workbench_format, workbench_table, write_selection_table
from narw_detector.scan import WINDOW_S, detections, window_starts
from narw_detector.spectrogram import RenderSpec

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")
CHECK = Path(__file__).parents[1] / "web" / "tests" / "check_pipeline.mjs"
DECODE = CHECK.parent / "decode.mjs"
N_OUT, FRAME_SPAN = 463, 259                    # the network's frames per 60 s window
TAU = 0.5


def stand_in(win: np.ndarray) -> np.ndarray:
    """check_pipeline.mjs's stand-in model: min(1, 10 * the peak |sample| of each frame's span)."""
    peaks = np.abs(win[:N_OUT * FRAME_SPAN]).reshape(N_OUT, FRAME_SPAN).max(1)
    return np.minimum(1.0, 10.0 * peaks.astype(np.float64)).astype(np.float32)


def python_table(path: Path, out: Path) -> str:
    """scan.scan_events with the stand-in in place of the network, then the table."""
    x, channel = read_2k(path)
    n = int(WINDOW_S * SAMPLE_RATE)
    n_in = RenderSpec().n_frames(n)
    events = []
    for s in window_starts(len(x)):
        probs = stand_in(window(x, int(s * SAMPLE_RATE), n))
        events += [(s + a, s + b, c) for a, b, c in window_events(probs, n_in)]
    write_selection_table(out, detections(merge(events), TAU), channel + 1)
    return out.read_text()


@pytest.mark.parametrize(("name", "sr", "subtype", "channels", "seconds", "calls"), [
    ("rec.wav", 2000, "PCM_16", 1, 150, [29.5, 59.7, 90.2, 140.0]),
    ("rec.wav", 48_000, "PCM_24", 2, 70, [10.0, 62.0]),
    ("rec.wav", 44_100, "FLOAT", 1, 65, [30.0]),
    ("rec.wav", 8000, "PCM_U8", 1, 61, [20.0]),
    ("rec.wav", 96_000, "PCM_32", 1, 40, [5.0]),
    ("rec.wav", 16_000, "DOUBLE", 1, 61, [45.0]),
    ("rec.flac", 64_000, "PCM_16", 1, 61, [20.0]),
    ("rec.flac", 2000, "PCM_24", 2, 150, [29.5, 90.2]),
    ("rec.flac", 22_050, "PCM_S8", 1, 61, [30.0]),
    ("rec.aif", 2000, "PCM_16", 1, 150, [29.5, 59.7, 90.2, 140.0]),
    ("rec.aiff", 48_000, "PCM_24", 2, 70, [10.0, 62.0]),
    # The sound on the third channel, after a silent one and a constant one.
    ("rec.wav", 2000, "PCM_16", 3, 150, [29.5, 59.7, 90.2, 140.0]),
    ("rec.flac", 64_000, "PCM_24", 3, 61, [20.0]),
    ("rec.aif", 2000, "PCM_16", 3, 150, [29.5, 59.7, 90.2, 140.0]),
])
def test_web_pipeline_matches_the_package(tmp_path, name, sr, subtype, channels, seconds, calls):
    x = recording(seconds, calls, sr=sr)
    if channels == 2:
        x = np.stack([x, recording(seconds, [], sr=sr, seed=1)], 1)
    if channels == 3:
        x = np.stack([np.zeros_like(x), np.full_like(x, 0.1), x], 1)
    wav = tmp_path / name
    sf.write(str(wav), x, sr, subtype=subtype, format="AIFF" if ".aif" in name else None)
    config = tmp_path / "narw_upcall.json"
    config.write_text(json.dumps(runtime_config(RenderSpec(), TAU, N_OUT)))
    r = subprocess.run([NODE, str(CHECK), str(config), str(wav), str(tmp_path / "js")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

    js = np.fromfile(tmp_path / "js" / "signal_2k.f32", dtype="<f4")
    py, _ = read_2k(wav)
    assert js.shape == py.shape, (js.shape, py.shape)
    np.testing.assert_allclose(js, py, rtol=0, atol=1e-7)
    want = python_table(wav, tmp_path / "py.txt")
    assert len(want.splitlines()) > 1, "the stand-in should detect the calls"
    assert (tmp_path / "js" / "table.txt").read_text() == want
    table = pd.read_csv(tmp_path / "py.txt", sep="\t", dtype=str, keep_default_na=False)
    workbench = workbench_table(table, f"~/{name}", workbench_format(sf.info(str(wav))))
    assert json.loads((tmp_path / "js" / "table.raventable").read_text()) == workbench


def flac_test_signal(sr: int) -> np.ndarray:
    """Stereo audio that makes libFLAC write each kind of frame: two seconds each of silence, a
    constant, loud noise, quiet noise, a sweep, and noise on a coarse grid (wasted bits). The
    second channel copies, follows or ignores the first, for the four stereo modes."""
    rng = np.random.default_rng(0)
    n = 2 * sr
    t = np.arange(n) / sr
    left = [np.zeros(n), np.full(n, 0.25), 0.99 * rng.uniform(-1, 1, n),
            0.001 * rng.standard_normal(n), 0.5 * np.sin(2 * np.pi * (100 * t + 200 * t**2)),
            np.round(0.3 * rng.standard_normal(n) * 64) / 64]
    right = [left[0], left[1], left[2], left[3] + 0.0005 * rng.standard_normal(n), np.zeros(n),
             0.03 * rng.standard_normal(n)]
    return np.clip(np.stack([np.concatenate(left), np.concatenate(right)], 1), -1, 0.999)


@pytest.mark.parametrize("level", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("subtype", ["PCM_S8", "PCM_16", "PCM_24"])
def test_web_flac_decoder_matches_soundfile(tmp_path, subtype, level):
    """web/src/engine/flac.js against libFLAC (via soundfile), sample for sample, mono and
    stereo; and the right channel, read when the left is silent, through every stereo mode."""
    x = flac_test_signal(8000)
    right = np.stack([np.zeros(len(x)), x[:, 1]], 1)
    for name, audio in [("mono.flac", x[:, 0]), ("stereo.flac", x), ("right.flac", right)]:
        path = tmp_path / name
        sf.write(str(path), audio, 8000, subtype=subtype, compression_level=level)
        r = subprocess.run([NODE, str(DECODE), str(path), str(tmp_path / "js.f32")],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        js = np.fromfile(tmp_path / "js.f32", dtype="<f4")
        want, _ = sf.read(str(path), dtype="float32", always_2d=True)
        np.testing.assert_array_equal(js, want[:, sounding_channel(want)])


@pytest.mark.parametrize(("subtype", "endian"), [
    ("PCM_S8", "FILE"), ("PCM_16", "FILE"), ("PCM_16", "LITTLE"), ("PCM_24", "FILE"),
    ("PCM_32", "FILE"), ("FLOAT", "FILE"), ("DOUBLE", "FILE"),
])
def test_web_aiff_reader_matches_soundfile(tmp_path, subtype, endian):
    """pipeline.js's AIFF reader against libsndfile, sample for sample, mono and stereo, and the
    right channel when the left is silent. FLOAT and DOUBLE make AIFF-C files (fl32, fl64),
    little-endian 16-bit an AIFF-C "sowt" one."""
    x = flac_test_signal(8000)
    right = np.stack([np.zeros(len(x)), x[:, 1]], 1)
    for name, audio in [("mono.aif", x[:, 0]), ("stereo.aiff", x), ("right.aiff", right)]:
        path = tmp_path / name
        sf.write(str(path), audio, 8000, subtype=subtype, endian=endian, format="AIFF")
        r = subprocess.run([NODE, str(DECODE), str(path), str(tmp_path / "js.f32")],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        js = np.fromfile(tmp_path / "js.f32", dtype="<f4")
        want, _ = sf.read(str(path), dtype="float32", always_2d=True)
        np.testing.assert_array_equal(js, want[:, sounding_channel(want)])


def test_web_flac_reports_a_cut_off_file(tmp_path):
    path = tmp_path / "rec.flac"
    sf.write(str(path), recording(60, [], sr=8000), 8000, subtype="PCM_16")
    data = path.read_bytes()
    path.write_bytes(data[:len(data) // 2])
    r = subprocess.run([NODE, str(DECODE), str(path), str(tmp_path / "js.f32")],
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "the file is cut off: it ends after" in r.stderr and "of its 1.0 minutes" in r.stderr
