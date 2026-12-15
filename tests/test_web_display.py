"""The web viewer's display engine (web/src/engine/dsp.ts, tools.ts), run in Node, against NumPy
and SciPy.

The viewer draws its own spectrogram, in real decibels (0 dB = a full-scale sine), from the
recording at 2 kHz; the detector never sees it. These tests hold the engine to the textbook
computation: tiles, levels, crops and the waveform against NumPy, the float16 encoding against
NumPy's, and the box tools against a synthetic upcall whose sweep is known."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage, signal

NODE = shutil.which("node")
CHECK = Path(__file__).parents[1] / "web" / "tests" / "check_display.ts"
SR = 2000
TILE_W = 512
PAD_DB = -200.0
BASE = 256                                      # samples per waveform block
SPEC = {"nfft": 256, "hop": 32, "window": "hann", "pad": 2}
CALL_T0, CALL_S, CALL_F0, CALL_F1 = 20.0, 1.0, 100.0, 200.0   # the synthetic upcall


def node_major() -> int:
    if NODE is None:
        return 0
    out = subprocess.run([NODE, "--version"], capture_output=True, text=True, check=True).stdout
    return int(out.strip().lstrip("v").split(".")[0])


# Node runs the TypeScript itself from version 23.6 (22.18 with a flag); CI installs Node 24.
pytestmark = pytest.mark.skipif(node_major() < 24, reason="needs Node.js 24 or later")


def recording() -> np.ndarray:
    """80 s of noise with one upcall: a 1 s sweep from 100 to 200 Hz at 20 s."""
    rng = np.random.default_rng(0)
    x = 0.002 * rng.standard_normal(80 * SR)
    t = np.arange(int(CALL_S * SR)) / SR
    sweep = CALL_F0 * t + (CALL_F1 - CALL_F0) / (2 * CALL_S) * t ** 2
    call = 0.05 * np.sin(2 * np.pi * sweep) * signal.windows.tukey(len(t), 0.2)
    a = int(CALL_T0 * SR)
    x[a:a + len(t)] += call
    return x.astype(np.float32)


def frames_db(x: np.ndarray, first: int, count: int) -> np.ndarray:
    """Base frames [first, first + count) -> dB [bins, count]; frames outside x are PAD_DB."""
    nfft, hop, pad = SPEC["nfft"], SPEC["hop"], SPEC["pad"]
    win = signal.get_window(SPEC["window"], nfft, fftbins=True)
    frames = sliding_window_view(x.astype(np.float64), nfft)[::hop]
    out = np.full((nfft * pad // 2 + 1, count), PAD_DB)
    lo, hi = max(first, 0), min(first + count, len(frames))
    mag = np.abs(np.fft.rfft(frames[lo:hi] * win, n=nfft * pad, axis=1))
    out[:, lo - first:hi - first] = 20 * np.log10(mag.T * 2 / win.sum() + 1e-10)
    return out


def leaf_tile(x: np.ndarray, level: int, index: int) -> np.ndarray:
    span = TILE_W << level
    base = frames_db(x, index * span, span)
    return base.reshape(len(base), TILE_W, 1 << level).max(axis=2)


def frame_at(t):
    return (np.asarray(t) * SR - SPEC["nfft"] / 2) / SPEC["hop"]


def reduce_minmax(lo: np.ndarray, hi: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Min of lo and max of hi over [edges[j], edges[j + 1]); an empty span takes its start."""
    starts = np.minimum(edges[:-1], len(lo) - 1)
    stop = max(int(edges[-1]), int(starts[-1]) + 1)
    return np.stack([np.minimum.reduceat(lo[:stop], starts),
                     np.maximum.reduceat(hi[:stop], starts)], axis=1)


def envelope(x: np.ndarray, t0: float, t1: float, cols: int) -> np.ndarray:
    """The waveform's [min, max] in `cols` columns: from the samples when a column holds fewer
    than 256 of them, else from whole 256-sample blocks. Past the end is silence."""
    if (t1 - t0) * SR / cols < BASE:
        a = round(t0 * SR)
        n = max(1, round(t1 * SR) - a)
        seg = np.zeros(n, np.float32)
        part = x[a:a + n]
        seg[:len(part)] = part
        return reduce_minmax(seg, seg, np.arange(cols + 1) * n // cols)
    blocks = np.concatenate([x, np.zeros(-len(x) % BASE, np.float32)]).reshape(-1, BASE)
    lo, hi = np.append(blocks.min(1), 0), np.append(blocks.max(1), 0)
    edges = np.linspace(t0 * SR / BASE, t1 * SR / BASE, cols + 1).astype(int)
    return reduce_minmax(lo, hi, np.minimum(edges, len(blocks)))


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    """The engine's answers to ASK, and the recording they are about."""
    x = recording()
    tmp = tmp_path_factory.mktemp("display")
    x.tofile(tmp / "x.f32")
    ask = {
        "spec": SPEC,
        "tiles": [[0, 0], [0, 7], [2, 1], [3, 1]],      # [3, 1] runs past the end
        "crops": [[19.6, 21.4, 50, 300, 160, 90, 0], [78, 82, 0, 1000, 120, 64, 1]],
        "waves": [[0, 80, 2000], [20, 20.4, 300], [3.3, 77.7, 811], [79.9, 80, 64]],
        "grows": [[20.5, 150], [60, 400]],
        # A tight box, and a loose one with noise frames on either side of the call.
        "measures": [[CALL_T0, CALL_T0 + CALL_S, 50, 300],
                     [CALL_T0 - 0.4, CALL_T0 + CALL_S + 0.4, 20, 450]],
        "halves": [0, -0.0, 1e-8, 6e-5, 3.0517578125e-05, -73.123, -96.46875, -96.53125,
                   -200, 65504, 1 / 3, -1e-3],
    }
    (tmp / "ask.json").write_text(json.dumps(ask))
    out = subprocess.run([NODE, str(CHECK), str(tmp / "x.f32"), str(tmp / "ask.json")],
                         capture_output=True, text=True, check=True).stdout
    return x, ask, json.loads(out)


def test_display_tiles_are_peak_held_decibels(engine):
    x, ask, got = engine
    bins = SPEC["nfft"] * SPEC["pad"] // 2 + 1
    for (level, index), tile in zip(ask["tiles"], got["tiles"], strict=True):
        tile = np.array(tile).reshape(bins, TILE_W)
        np.testing.assert_allclose(tile, leaf_tile(x, level, index), atol=2e-3)
    pair = np.array(got["pair"]).reshape(bins, TILE_W)
    both = np.concatenate([leaf_tile(x, 0, 0), leaf_tile(x, 0, 1)], axis=1)
    np.testing.assert_allclose(pair, np.maximum(both[:, 0::2], both[:, 1::2]), atol=2e-3)


def test_display_decibels_put_a_full_scale_sine_at_0_db():
    """The scale the tiles are held to: a full-scale sine centred on a bin reads 0 dB."""
    bin_hz = SR / (SPEC["nfft"] * SPEC["pad"])
    sine = np.sin(2 * np.pi * 64 * bin_hz * np.arange(4 * SR) / SR).astype(np.float32)
    assert frames_db(sine, 0, 10).max() == pytest.approx(0, abs=0.01)


def levels_db(x: np.ndarray) -> np.ndarray:
    """The frames the levels are taken from: 16 windows of 512 frames spread over the recording,
    or all of a short one, less the frames of digital silence (all samples equal) unless there
    is nothing else."""
    frames = (len(x) - SPEC["nfft"]) // SPEC["hop"] + 1
    starts = (np.arange(0, frames, 512) if frames <= 16 * 512
              else np.linspace(0, frames - 512, 16).round().astype(int))
    db = np.concatenate([frames_db(x, a, min(512, frames - a)) for a in starts], axis=1)
    index = np.concatenate([np.arange(a, a + min(512, frames - a)) for a in starts])
    windows = sliding_window_view(x, SPEC["nfft"])[::SPEC["hop"]][index]
    sound = windows.max(axis=1) != windows.min(axis=1)
    return db[:, sound] if sound.any() else db


def test_display_levels_match_numpy(engine):
    x, _, got = engine
    db = levels_db(x)
    lv = got["levels"]
    for name, q in [("p01", 1), ("p50", 50), ("p99", 99), ("p999", 99.9)]:
        assert lv["percentiles"][name] == pytest.approx(np.percentile(db, q), abs=2e-3)
    assert lv["floor_db"] == lv["percentiles"]["p50"]
    edges = -160 + np.arange(181)
    counts, _ = np.histogram(np.clip(db, edges[0], edges[-1]), bins=edges)
    assert np.abs(np.array(lv["hist"]["counts"]) - counts).sum() <= 10   # edge values may tip
    np.testing.assert_allclose(lv["bin_median"], np.median(db, axis=1), atol=2e-3)


def loudness_db(x: np.ndarray) -> float:
    """The median over whole seconds of each second's RMS in dBFS, less seconds of digital
    silence: what playback is set from."""
    seconds = x[:len(x) // SR * SR].reshape(-1, SR).astype(np.float64)
    seconds = seconds[seconds.max(axis=1) != seconds.min(axis=1)]
    return 20 * np.log10(np.median(np.sqrt((seconds ** 2).mean(axis=1))))


def test_display_loudness_matches_numpy(engine):
    x, _, got = engine
    assert got["loudness"] == pytest.approx(loudness_db(x), abs=1e-3)


def test_display_levels_leave_out_digital_silence(tmp_path):
    """A recording that is two thirds zeros and a constant: its levels are its sound's, not the
    silence's, so the view is exposed for the sound."""
    x = recording()
    quiet = x.copy()
    quiet[22 * SR:58 * SR] = 0
    quiet[61 * SR:77 * SR] = 0.01
    quiet.tofile(tmp_path / "x.f32")
    ask = {"spec": SPEC, "tiles": [], "crops": [], "waves": [], "grows": [], "measures": [],
           "halves": []}
    (tmp_path / "ask.json").write_text(json.dumps(ask))
    out = subprocess.run([NODE, str(CHECK), str(tmp_path / "x.f32"), str(tmp_path / "ask.json")],
                         capture_output=True, text=True, check=True).stdout
    got = json.loads(out)
    lv = got["levels"]
    db = levels_db(quiet)
    assert db.shape[1] < 0.4 * levels_db(x).shape[1]
    assert lv["floor_db"] == pytest.approx(np.percentile(db, 50), abs=2e-3)
    np.testing.assert_allclose(lv["bin_median"], np.median(db, axis=1), atol=2e-3)
    # The noise's floor, give or take what the frames at the silence's edges add.
    assert lv["floor_db"] == pytest.approx(np.percentile(levels_db(x), 50), abs=1.5)
    # Playback is set from the sound too: the zeros and the constant are not counted.
    assert got["loudness"] == pytest.approx(loudness_db(quiet), abs=1e-3)
    assert got["loudness"] == pytest.approx(loudness_db(x), abs=1.0)


def test_display_crops_are_bilinear(engine):
    x, ask, got = engine
    median = np.array(got["levels"]["bin_median"])
    bin_hz = SR / (SPEC["nfft"] * SPEC["pad"])
    for (t0, t1, f0, f1, w, h, flat), image in zip(ask["crops"], got["crops"], strict=True):
        cols = frame_at(t0 + (np.arange(w) + 0.5) * (t1 - t0) / w)
        rows = (f0 + (np.arange(h) + 0.5) * (f1 - f0) / h) / bin_hz
        first, last = int(np.floor(cols[0])), int(np.ceil(cols[-1]))
        db = frames_db(x, first, last - first + 1) - (median[:, None] if flat else 0)
        grid = np.meshgrid(rows, cols - first, indexing="ij")
        want = ndimage.map_coordinates(db, grid, order=1, mode="nearest")
        np.testing.assert_allclose(np.array(image).reshape(h, w), want, atol=2e-3)


def test_display_waveform_is_min_and_max_per_column(engine):
    x, ask, got = engine
    for (t0, t1, cols), env in zip(ask["waves"], got["waves"], strict=True):
        np.testing.assert_array_equal(np.array(env, np.float32).reshape(cols, 2),
                                      envelope(x, t0, t1, cols))


def test_display_grow_boxes_the_call_and_not_the_noise(engine):
    _, _, got = engine
    box, nothing = got["grows"]
    assert nothing is None
    assert box["t0"] == pytest.approx(CALL_T0, abs=0.25) and box["t1"] == pytest.approx(
        CALL_T0 + CALL_S, abs=0.25)
    assert box["f0"] == pytest.approx(CALL_F0, abs=25) and box["f1"] == pytest.approx(
        CALL_F1, abs=25)


def test_display_measure_reads_the_sweep(engine):
    _, _, got = engine
    for m in got["measures"]:
        assert m["sweep_hz_s"] == pytest.approx((CALL_F1 - CALL_F0) / CALL_S, rel=0.1)
        assert CALL_F0 < m["peak_hz"] < CALL_F1
        assert m["snr_db"] > 20
        t, f = np.array(m["contour"]).T
        assert np.all(np.diff(f) > -5)                   # an upsweep, frame by frame


def test_display_float16_matches_numpy(engine):
    _, ask, got = engine
    want = np.array(ask["halves"], np.float32).astype(np.float16).view(np.uint16)
    np.testing.assert_array_equal(got["halves"], want)
