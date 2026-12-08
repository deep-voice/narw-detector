# Run the detector in Raven Intelligence

Raven Intelligence, from the Cornell Lab of Ornithology's K. Lisa Yang Center for Conservation
Bioacoustics, runs machine-learning models on recordings without any code. The detector is
available as two Raven Intelligence model packages.

## What it shows

Raven Intelligence cuts each recording into segments of a fixed length and scores each segment as
a whole. The detector reads 60 s at a time, so each row of Raven's output covers **one minute** of
a recording. The two packages differ in what they say about that minute:

- **`NARW_Upcall_2000Hz`, one label (`upcall`).** The row's score is the highest confidence of any
  upcall detection in the minute, or 0 when there is none.
- **`NARW_Upcall_Slots_2000Hz`, six labels, one per 10 s of the minute:** `upcall 0-10 s`,
  `upcall 10-20 s`, ..., `upcall 50-60 s`. Each label's score is the highest probability any
  upcall detection reaches inside its 10 s, or 0 when there is none.
  - Raven lists a minute once for every label whose score reaches the threshold. A minute with
    calls in three of its 10 s slots gives three rows.
  - Each row's begin and end times still span the whole minute. The label says where in the
    minute to look.
  - A call that crosses the boundary between two slots can be listed in both.

Both packages decode detections the same way as `narw-detect`, and they flag the same minutes:
the highest of a minute's six slot scores is its score in the one-label package. With Raven's
threshold at the model's operating point, **0.5926**, the rows are the minutes (or the slots)
that hold a detection.

**Which to use.** To find and check the calls, use `NARW_Upcall_Slots_2000Hz`: it narrows each
detection to 10 s of the minute. For one row per minute, for example to count the minutes with
calls, use `NARW_Upcall_2000Hz`: the slot package lists a minute once for each slot with a
detection, so its rows do not count minutes. Both can be installed and run on the same recordings.

Neither package gives a call's start and end time, or counts calls. For those, run
[`narw-detect`](../README.md#detect-upcalls), which also writes a Raven selection table per
recording.

Each minute is read on its own, while `narw-detect` reads overlapping windows. So the packages
and `narw-detect` can differ for a call near the boundary between two minutes. The performance
figures in the [README](../README.md#results) are for `narw-detect`, per call.

## Get a package

Raven Intelligence does **not** resample: it gives the model the samples at the recording's own
rate. A package therefore works at exactly one sample rate, and at any other rate its scores are
wrong. Check your recordings' sample rate first (with SoX, for example:
`soxi -r recording.wav`).

- **2000 Hz recordings:** download `NARW_Upcall_2000Hz_raven.zip` or
  `NARW_Upcall_Slots_2000Hz_raven.zip` from the
  [release](https://github.com/deep-voice/narw-detector/releases/tag/v0.1.0).
- **Recordings at a multiple of 2000 Hz** (8000, 16,000, 48,000, 96,000 Hz, ...): build a package
  for that rate. Set up this repository and download the model first (see the README's Setup),
  then run:

  ```bash
  uv run narw-raven --model model/ --sample-rate 8000 --out raven/
  ```

  This writes `raven/NARW_Upcall_8000Hz.ravenmodel` and the folder `raven/NARW_Upcall_8000Hz/`.
  Add `--slots` for the six-label package, `NARW_Upcall_Slots_8000Hz`. The package decimates the
  audio to 2000 Hz inside the model, with the same filter `narw-detect` resamples with.
- **Other rates** (44,100 Hz, for example): convert the recordings to 2000 Hz, then use a
  2000 Hz package. With SoX: `sox recording.wav -r 2000 recording_2k.wav`.

## Install

1. Unzip the download. It holds two items: a `.ravenmodel` file and a folder of the same name,
   for example `NARW_Upcall_2000Hz.ravenmodel` and `NARW_Upcall_2000Hz`.
2. Move both into Raven Intelligence's `Models` folder, side by side. On macOS that is
   `~/Raven Workbench/Raven Intelligence/Models/`. Keep both names as they are: the model file
   inside the folder must be named after the folder.
3. Restart Raven Intelligence. The package appears in its list of models. Both packages can be
   installed at once.

## Run

1. Choose the package, and add the recordings. Every recording must be at the package's sample
   rate.
2. Set the **threshold** in the Run panel to **0.5926**.
   - Raven applies this one threshold to every label, and ignores the thresholds in the package's
     `classes.csv`.
   - Raven's default threshold is lower. At the default, the table also lists minutes (or slots)
     in which the detector found no upcall.
3. Make the segments not overlap, so that each minute is scored once: set the **hop** to 60 s
   (60,000 ms), or the **overlap** to 0, whichever the Run panel shows.
4. Choose an **output folder**. Raven writes one table per recording, by default into your home
   folder.

## Read the output

Each row is one minute: its begin and end time in the recording, its label and its score.

- With `NARW_Upcall_2000Hz`, open the recording at that minute in Raven to find the call.
- With `NARW_Upcall_Slots_2000Hz`, the label narrows it to 10 s. For example, a row from 3:00 to
  4:00 labelled `upcall 10-20 s` holds a detection between 3:10 and 3:20.

The score is a detection confidence, the same quantity `narw-detect` thresholds: to choose a
threshold for your own recordings, see
[Choose the threshold](../README.md#choose-the-threshold-for-your-recordings).

### Find the call in the spectrogram

Upcalls rise through about 90–210 Hz in about one second, while the spectrogram of a 2 kHz
recording spans 0–1000 Hz. In a quiet recording the calls can be faint, and noise below 100 Hz
can be the brightest part of the picture. To see them:

1. zoom the frequency axis to about 0–300 Hz;
2. zoom the time axis to 10–20 s around the minute or slot in the row;
3. use a spectrogram window of about 0.25 s (512 samples at 2 kHz) with 85–90% overlap;
4. raise the brightness and contrast until the background is dark but not black.
