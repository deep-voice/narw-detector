"""The Raven Intelligence package: in-model decimation, the minute score, the files Raven reads."""
import json
import subprocess
import sys
import zipfile

import numpy as np
import pytest
import torch
from scipy.signal import resample_poly

from conftest import recording
from narw_detector.events import window_events
from narw_detector.model import DualStreamSed
from narw_detector.ravenmodel import MinuteScore, build_package, segment_score
from narw_detector.spectrogram import RenderSpec
from narw_detector.weights import save_model

N_IN, N_OUT = 6 * 309, 463                     # one 60 s window: spectrogram and output frames


@pytest.mark.parametrize("sr", [8000, 48000])
def test_decimation_matches_resample_poly(sr):
    x = recording(60, [12.0, 41.5], sr=sr, seed=1)
    module = MinuteScore(DualStreamSed(width=32), RenderSpec(), sr)
    mine = module.decimate(torch.from_numpy(x)[None])[0].numpy()
    ref = resample_poly(x.astype(np.float64), 1, sr // 2000)
    assert mine.shape == ref.shape == (120_000,)
    np.testing.assert_allclose(mine, ref, atol=1e-6, rtol=0)


def test_segment_score_is_the_highest_event_confidence():
    rng = np.random.default_rng(0)
    probs = rng.uniform(0, 0.45, (200, N_OUT))
    spikes = rng.random((200, N_OUT)) < 0.03           # isolated frames and short runs over 0.4
    probs[spikes] = rng.uniform(0.4, 1.0, spikes.sum())
    probs[:3] = 0.1                                    # row 0: no event at all
    probs[1, 76] = 0.9                                 # one frame alone is not an event
    probs[2, 76:78] = [0.7, 0.8]                       # a run across the first slot boundary
    expect = [max((c for _, _, c in window_events(p, N_IN)), default=0.0) for p in probs]
    got = segment_score(torch.from_numpy(probs).float()).numpy()
    np.testing.assert_allclose(got, expect, atol=1e-6)
    assert got[0] == got[1] == 0 and abs(got[2] - 0.8) < 1e-6


def test_package_has_the_files_raven_reads(tmp_path):
    torch.manual_seed(0)
    net = DualStreamSed(width=32)
    model = save_model(tmp_path / "model", net, 32, RenderSpec(), tau=0.6)
    folder = build_package(model, 2000, tmp_path / "raven")
    name = "NARW_Upcall_2000Hz"
    assert folder == tmp_path / "raven" / name
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        [f"{name}.pt", "labels.txt", "classes.csv", "README.txt"])
    assert (folder / "labels.txt").read_text() == "upcall\n"
    assert (folder / "classes.csv").read_text() == "class,threshold\nupcall,0.6000\n"
    cfg = json.loads((tmp_path / "raven" / f"{name}.ravenmodel").read_text())
    assert cfg["modelDirectory"] == {"path": name}
    assert cfg["labelsFilePath"] == {"path": f"{name}/labels.txt"}
    assert cfg["inputTensors"]["wav"]["dimensions"] == [-1, 120_000]
    assert cfg["outputTensors"]["scores"]["dimensions"] == [-1, 1]
    assert cfg["minSampleRate"] == cfg["maxSampleRate"] == 2000
    assert cfg["minSampleDuration"] == cfg["maxSampleDuration"] == 60
    assert cfg["activationType"] == "NONE" and cfg["engine"] == "PYTORCH"

    loaded = torch.jit.load(str(folder / f"{name}.pt"))
    x = torch.from_numpy(np.stack([recording(60, [20.0], seed=s) for s in range(4)]))
    with torch.no_grad():
        got, ref = loaded(x), MinuteScore(net.eval(), RenderSpec(), 2000)(x)
    assert got.shape == (4, 1)
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=0)


@pytest.mark.parametrize("sr", [2000, 8000])
def test_package_follows_the_input_device_and_holds_no_build_paths(tmp_path, sr):
    """Raven also runs packages on GPUs (MPS on a Mac), and a device written into the traced code
    stays fixed to it. TorchScript's debug records would carry the build machine's source paths."""
    model = save_model(tmp_path / "model", DualStreamSed(width=32), 32, RenderSpec(), tau=0.6)
    folder = build_package(model, sr, tmp_path / "raven")
    pt = folder / f"{folder.name}.pt"
    with zipfile.ZipFile(pt) as z:
        assert not [n for n in z.namelist() if n.endswith(".debug_pkl")]
    loaded = torch.jit.load(str(pt))
    assert "torch.device(" not in "".join(m.code for m in loaded.modules() if hasattr(m, "code"))


def test_cli_rejects_a_rate_that_is_not_a_multiple_of_2000(tmp_path):
    r = subprocess.run([sys.executable, "-m", "narw_detector.ravenmodel", "--model", "m",
                        "--sample-rate", "44100", "--out", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "multiple of 2000" in r.stderr
