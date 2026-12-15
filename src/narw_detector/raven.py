"""Raven tables: Raven Pro selection tables (tab-separated text), written and read, and Raven
Workbench event tables (.raventable, JSON), written.

Written: per recording, `<recording stem>.selections.txt`, one row per detection. The detector
localises calls in time only, so Low/High Freq is a fixed 50-250 Hz band around the upcall;
Confidence is the detection's peak probability. Beside it, `<recording stem>.raventable` holds the
same selections for Raven Workbench (Raven Annotate), which does not open .txt tables directly.
It names the recording by its absolute path, so opening the table opens the recording with it;
if the recording has moved, Raven asks for its folder and saves the table with the new path.

Read (annotations for training): the analyst's own tables. Begin/End Time (s) give the call.
A table made over a single recording names it by its file name (`<recording stem>.*.txt`, Raven's
default `<stem>.Table.1.selections.txt`); a table made over a file sequence carries "Begin File"
and "File Offset (s)" columns, and those place each call in its file.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import soundfile as sf

LOW_HZ, HIGH_HZ = 50.0, 250.0
BEGIN, END = "Begin Time (s)", "End Time (s)"

# A .raventable's times are nanoseconds from a reference instant. The recording's clock time is
# not known, so it starts at the epoch, as Raven starts a file whose name gives no time.
EPOCH = "1970-01-01T00:00:00Z"
# Raven Workbench names a file's format and sample encoding in libsndfile's words.
WORKBENCH_TYPES = {"WAV": "Microsoft WAV format (little endian).",
                   "WAVEX": "MS WAVE with WAVEFORMATEX",
                   "FLAC": "FLAC lossless file format",
                   "AIFF": "Apple/SGI AIFF format (big endian)."}
WORKBENCH_ENCODINGS = {"PCM_S8": ("Signed 8 bit data", 8), "PCM_16": ("Signed 16 bit data", 16),
                       "PCM_24": ("Signed 24 bit data", 24), "PCM_32": ("Signed 32 bit data", 32),
                       "PCM_U8": ("Unsigned 8 bit data (WAV and RAW only)", 8),
                       "FLOAT": ("32 bit float data", 32), "DOUBLE": ("64 bit float data", 64),
                       "ULAW": ("U-Law encoded.", 8), "ALAW": ("A-Law encoded.", 8)}


def write_selection_table(path: Path, events: list[tuple[float, float, float]],
                          channel: int) -> None:
    """events (t0_s, t1_s, confidence) in file seconds, found on the recording's channel
    (counted from 1, as Raven does) -> a Raven selection table at path."""
    table = pd.DataFrame({
        "Selection": range(1, len(events) + 1),
        "View": "Spectrogram 1",
        "Channel": channel,
        BEGIN: [round(e[0], 4) for e in events],
        END: [round(e[1], 4) for e in events],
        "Low Freq (Hz)": LOW_HZ,
        "High Freq (Hz)": HIGH_HZ,
        "Confidence": [round(e[2], 4) for e in events],
    })
    table.to_csv(path, sep="\t", index=False)


def _duration(frames: int, sample_rate: int) -> dict:
    seconds, rest = divmod(frames, sample_rate)
    return {"seconds": seconds, "nanos": math.floor(rest * 1e9 / sample_rate + 0.5)}


def _ns(seconds: str) -> int:
    return math.floor(float(seconds) * 1e9 + 0.5)


def workbench_format(info) -> dict:
    """A recording's soundfile.info -> Raven Workbench's description of its audio. An encoding
    Raven's list lacks keeps libsndfile's own name."""
    encoding, bits = WORKBENCH_ENCODINGS.get(info.subtype, (info.subtype_info, 16))
    return {"sampleLength": info.frames, "numChannels": info.channels,
            "type": WORKBENCH_TYPES.get(info.format, info.format_info), "encoding": encoding,
            "sampleRate": float(info.samplerate), "sampleSizeInBits": bits,
            "duration": _duration(info.frames, info.samplerate), "scaleFactor": 1.0}


def workbench_table(selections: pd.DataFrame, recording: str, fmt: dict) -> dict:
    """A selection table, read as text -> the same selections as a Raven Workbench event table
    over the one recording at `recording`, whose audio Raven describes as fmt (workbench_format).
    The columns after High Freq (Hz) become each event's annotations, their text unchanged. The
    web app's pipeline.js workbenchTable makes the same table."""
    n, rate = fmt["sampleLength"], int(fmt["sampleRate"])
    whole = _duration(n, rate)
    zone = {"zoneId": "Z"}
    signal = {
        "padGaps": False, "targetRate": 0.0, "fileOrder": "TIMESTAMP", "signalFormat": fmt,
        "fileList": [{"filePath": {"path": recording}, "fileFormat": fmt, "startTime": EPOCH,
                      "zoneId": zone, "durationRaw": whole, "durationExpected": whole,
                      "samplesRaw": n}],
        "rootPath": {"path": recording[:recording.rindex("/")]},
        "durationComposite": whole, "durationRaw": whole, "extentRaw": {"start": 0, "end": n},
        "extentComposite": {"start": 0, "end": n}, "referenceTime": EPOCH, "zoneId": zone,
    }
    notes = list(selections.columns[7:])
    events = [{"id": int(r["Selection"]), "channel": int(r["Channel"]), "groupId": 0,
               "minTime": _ns(r[BEGIN]), "maxTime": _ns(r[END]),
               "minFreq": float(r["Low Freq (Hz)"]), "maxFreq": float(r["High Freq (Hz)"]),
               "reference": EPOCH, "fileList": [recording],
               "annotationMap": {c: r[c] for c in notes}}
              for r in selections.to_dict("records")]
    return {"TABLE_VERSION": "v3", "eventList": events, "signal": signal,
            "displayedColumnIds": None, "annotationColumnConfigs": [],
            "measurementColumnConfigs": None}


def write_workbench_table(path: Path, selections: Path, recording: Path) -> None:
    """The selection table at `selections` -> a Raven Workbench table at path with the same
    selections, naming the recording by its absolute path."""
    table = pd.read_csv(selections, sep="\t", dtype=str, keep_default_na=False)
    fmt = workbench_format(sf.info(str(recording)))
    path.write_text(json.dumps(workbench_table(table, recording.resolve().as_posix(), fmt),
                               indent=2) + "\n")


def read_selection_table(path: Path, recordings: set[str]) -> pd.DataFrame:
    """One analyst table -> rows (file, start_s, end_s[, label]) in file seconds.

    recordings: the file names of the audio, so a single-recording table can be matched to its
    recording by name. A "label" column (any case) is kept when present."""
    t = pd.read_csv(path, sep="\t")
    if not {BEGIN, END} <= set(t.columns):
        raise ValueError(f"{path}: no '{BEGIN}' / '{END}' columns")
    if "View" in t.columns:
        t = t[t["View"].str.startswith("Spectrogram")]
    label = next((c for c in t.columns if c.lower() == "label"), None)
    if "Begin File" in t.columns:
        if "File Offset (s)" not in t.columns:
            raise ValueError(f"{path}: 'Begin File' without 'File Offset (s)'")
        out = pd.DataFrame({"file": t["Begin File"].astype(str).map(lambda s: Path(s).name),
                            "start_s": t["File Offset (s)"].astype(float)})
        out["end_s"] = out.start_s + (t[END] - t[BEGIN]).astype(float).to_numpy()
    else:
        out = pd.DataFrame({"file": _recording_of(path, recordings),
                            "start_s": t[BEGIN].astype(float), "end_s": t[END].astype(float)})
    if label is not None:
        out["label"] = t[label].astype(str).str.strip().str.lower().to_numpy()
    return out.reset_index(drop=True)


def _recording_of(table: Path, recordings: set[str]) -> str:
    """The recording a single-recording table belongs to: the one whose stem starts the table's
    file name (the longest such stem, so 'a1.wav' wins over 'a.wav' for 'a1.Table.1...')."""
    hits = [r for r in recordings if table.name.startswith(Path(r).stem + ".")]
    if not hits:
        raise ValueError(f"{table.name}: names no recording (expected "
                         "'<recording stem>.<...>.txt') and has no 'Begin File' column")
    return max(hits, key=lambda r: len(Path(r).stem))
