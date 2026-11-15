# Run the detector in Raven Intelligence

Raven Intelligence, from the Cornell Lab of Ornithology's K. Lisa Yang Center for Conservation
Bioacoustics, runs machine-learning models on recordings without any code. The detector is
available as a Raven Intelligence model package.

## What it shows

Raven Intelligence cuts each recording into segments of a fixed length and gives one score per
segment. The detector reads 60 s at a time, so:

- each row of Raven's output is **one minute** of a recording;
- the row's score is the highest confidence of any upcall detection in that minute, or 0 when
  there is none. The package decodes detections the same way as `narw-detect`;
- with Raven's threshold at the model's operating point, **0.5926**, the rows are the minutes
  that hold a detection.

The package gives no call times and no call counts. For the start and end of each call, run
[`narw-detect`](../README.md#detect-upcalls), which also writes a Raven selection table per
recording.

Each minute is read on its own, while `narw-detect` reads overlapping windows. So the two can
differ for a call near the boundary between two minutes. The performance figures in the
[README](../README.md#results) are for `narw-detect`, per call.

## Get the package

Raven Intelligence does **not** resample: it gives the model the samples at the recording's own
rate. A package therefore works at exactly one sample rate, and at any other rate its scores are
wrong. Check your recordings' sample rate first (with SoX, for example:
`soxi -r recording.wav`).

- **2000 Hz recordings:** download `NARW_Upcall_2000Hz_raven.zip` from the
  [release](https://github.com/deep-voice/narw-detector/releases/tag/v0.1.0).
- **Recordings at a multiple of 2000 Hz** (8000, 16,000, 48,000, 96,000 Hz, ...): build a package
  for that rate. Set up this repository and download the model first (see the README's Setup),
  then run:

  ```bash
  uv run narw-raven --model model/ --sample-rate 8000 --out raven/
  ```

  This writes `raven/NARW_Upcall_8000Hz.ravenmodel` and the folder `raven/NARW_Upcall_8000Hz/`.
  The package decimates the audio to 2000 Hz inside the model, with the same filter `narw-detect`
  resamples with.
- **Other rates** (44,100 Hz, for example): convert the recordings to 2000 Hz, then use the
  2000 Hz package. With SoX: `sox recording.wav -r 2000 recording_2k.wav`.

## Install

1. Unzip the download. It holds two items: the file `NARW_Upcall_2000Hz.ravenmodel` and the folder
   `NARW_Upcall_2000Hz`.
2. Move both into Raven Intelligence's `Models` folder, side by side. On macOS that is
   `~/Raven Workbench/Raven Intelligence/Models/`. Keep both names as they are: the model file
   inside the folder must be named after the folder.
3. Restart Raven Intelligence. `NARW_Upcall_2000Hz` appears in its list of models.

## Run

1. Choose `NARW_Upcall_2000Hz`, and add the recordings. Every recording must be at the package's
   sample rate.
2. Set the **threshold** in the Run panel to **0.5926**.
   - Raven applies this one threshold, and ignores the threshold in the package's `classes.csv`.
   - Raven's default threshold is lower. At the default, the table also lists minutes in which
     the detector found no upcall.
3. Make the segments not overlap, so that each minute is scored once: set the **hop** to 60 s
   (60,000 ms), or the **overlap** to 0, whichever the Run panel shows.
4. Choose an **output folder**. Raven writes one table per recording, by default into your home
   folder.

## Read the output

Each row is one minute: its begin and end time in the recording, and its score. To find the call,
open the recording at that minute in Raven. The score is a detection confidence, the same
quantity `narw-detect` thresholds: to choose a threshold for your own recordings, see
[Choose the threshold](../README.md#choose-the-threshold-for-your-recordings).
