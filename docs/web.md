# The web app

The web app runs the detector in a web browser, on any operating system, with nothing to install:
<https://deep-voice.github.io/narw-detector/>. Choose recordings, and it makes one Raven Pro
selection table per recording, with one selection on each detected upcall.

The recordings stay on your computer. The detector runs inside the browser tab, and nothing is
uploaded. The page loads the model from this site and the ONNX Runtime Web library from the
jsDelivr CDN.

## Use

1. Drop WAV or FLAC recordings, or a folder of them, on the page, or click *Choose recordings*
   or *Choose a folder*. Any sample rate works, and only the first channel is read. For AIFF or
   other formats, convert the files to WAV, or use [`narw-detect`](../README.md#detect-upcalls).
   FLAC can be up to 24-bit.
2. The recordings are processed one at a time. Each one shows its progress, then its number of
   upcalls and a *Download table* link. A file that cannot be read is marked, and the others go
   on. So is a FLAC file that was cut off (for example, a download that did not finish): the app
   says how much of it there is.
3. *Download all tables (.zip)* gives every table in one ZIP file, in the same folders as the
   recordings.

To see the upcalls, open a recording in Raven Pro, then *File > Open Selection Table* and choose
its `<recording>.selections.txt`. Each selection spans one call in time, with a fixed 50–250 Hz
band (the detector does not measure frequency) and a `Confidence` column.

A recording is read 30 s at a time, so its length is not limited by memory. The model reads
2 kHz audio, so a recording at another rate is resampled first, which takes time too. In a
Chromium browser on an Apple M3 Pro, an hour of audio took about 15 s at 2 kHz (WAV), 26 s at
44.1 kHz (24-bit stereo WAV) and 22 s at 64 kHz (a NOAA FLAC recording). The model runs on one
processor core, in the browser tab.

## How its results compare with narw-detect

The web app runs `narw-detect`'s steps: the same resampling to 2 kHz (scipy's `resample_poly`),
60 s windows at a 30 s hop, event decoding, merging, threshold (0.5926) and table format.
`tests/test_web.py` checks this: on WAV and FLAC files of nine encodings and sample rates, with
a stand-in for the network, the app's 2 kHz signal is within 1e-7 of the package's, and its
tables are identical. FLAC is decoded by the app's own decoder (`web/flac.js`); its samples are
identical to libFLAC's (through soundfile) on test files of each kind of FLAC frame, and on the
first 30 minutes of a NOAA recording.

The network runs as an ONNX model (`narw-onnx`). Run by ONNX Runtime in Python, its frame
probabilities are within 1e-5 of PyTorch's on the demo recording. In the browser, ONNX Runtime's
WebAssembly build rounds differently, and they are within 9e-5. On the demo recording, the web
app finds the same 21 upcalls as `narw-detect`, with the same start and end times, and 3 of the
21 confidences differ by 0.0001. On 30 minutes of a 64 kHz NOAA FLAC recording, it finds the same
25 upcalls, and 1 confidence differs by 0.0001. So a confidence can differ from `narw-detect`'s in
the fourth decimal, and a detection whose confidence is within about 0.0001 of the threshold can appear in
one and not the other.

## Run it on your own computer

The page needs the model files next to it, in `web/model/`, and a local web server (a browser does
not run it from a `file://` address):

```bash
uv run narw-onnx --model model/ --out web/model/
python -m http.server --directory web 8000
```

Then open <http://localhost:8000>.

## Publish it

For maintainers. The workflow `.github/workflows/pages.yml` publishes `web/` to GitHub Pages with
the model downloaded from the release `v0.1.0`, on every push to `main` that changes `web/`, or
from the Actions tab (*Web app > Run workflow*).

1. Export the model, `uv run narw-onnx --model model/ --out web/model/`, and add
   `web/model/narw_upcall.onnx` and `web/model/narw_upcall.json` to the release `v0.1.0`.
2. In the repository's *Settings > Pages*, set *Source* to *GitHub Actions*.
3. Run the workflow.

## How it is built

- `web/index.html` and `web/app.js`: the page.
- `web/worker.js`: loads the model and runs it on one recording at a time, off the page's main
  thread.
- `web/pipeline.js`: reading WAV files, resampling, the scan, decoding and the table. Each part
  follows its Python counterpart in `src/narw_detector/`: change them together.
- `web/flac.js`: FLAC decoding, frame by frame (RFC 9639). A browser's own decoder reads a whole
  file into memory at once, and Chromium's refuses sample rates below 3 kHz.
- `web/zip.js`: the ZIP file of all tables.
- `src/narw_detector/onnxmodel.py` (`narw-onnx`): exports the model. PyTorch's ONNX exporter
  cannot export `torch.fft`, so the exported graph computes the spectrogram's DFT as a matrix
  product. The export is checked against PyTorch before it is written.
