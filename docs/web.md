# The web app

The web app runs the detector in a web browser, on any operating system, with nothing to install:
<https://deep-voice.github.io/narw-detector/>. Choose recordings, and it makes one Raven Pro
selection table per recording, with one selection on each detected upcall.

The recordings stay on your computer. The detector runs inside the browser tab, and nothing is
uploaded. The page loads the model from this site and the ONNX Runtime Web library from the
jsDelivr CDN.

## Use

1. Drop WAV recordings, or a folder of them, on the page, or click *Choose recordings* or
   *Choose a folder*. Any sample rate works, and only the first channel is read. The app reads
   WAV only: for FLAC or AIFF, convert the files to WAV, or use
   [`narw-detect`](../README.md#detect-upcalls).
2. The recordings are processed one at a time. Each one shows its progress, then its number of
   upcalls and a *Download table* link. A file that cannot be read is marked, and the others go on.
3. *Download all tables (.zip)* gives every table in one ZIP file, in the same folders as the
   recordings.

To see the upcalls, open a recording in Raven Pro, then *File > Open Selection Table* and choose
its `<recording>.selections.txt`. Each selection spans one call in time, with a fixed 50–250 Hz
band (the detector does not measure frequency) and a `Confidence` column.

A recording is read 30 s at a time, so its length is not limited by memory. In a Chromium
browser on an Apple M3 Pro, 20 minutes of 2 kHz audio took 4.8 s, and the same 20 minutes at
44.1 kHz (24-bit stereo) about 9 s.

## How its results compare with narw-detect

The web app runs `narw-detect`'s steps: the same resampling to 2 kHz (scipy's `resample_poly`),
60 s windows at a 30 s hop, event decoding, merging, threshold (0.5926) and table format.
`tests/test_web.py` checks this: on WAV files of six encodings and sample rates, with a stand-in
for the network, the app's 2 kHz signal is within 1e-7 of the package's, and its tables are
identical.

The network runs as an ONNX model (`narw-onnx`). Run by ONNX Runtime in Python, its frame
probabilities are within 1e-5 of PyTorch's on the demo recording. In the browser, ONNX Runtime's
WebAssembly build rounds differently, and they are within 9e-5. On the demo recording, the web
app finds the same 21 upcalls as `narw-detect`, with the same start and end times, and 3 of the
21 confidences differ by 0.0001. So a confidence can differ from `narw-detect`'s in the fourth
decimal, and a detection whose confidence is within about 0.0001 of the threshold can appear in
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
- `web/zip.js`: the ZIP file of all tables.
- `src/narw_detector/onnxmodel.py` (`narw-onnx`): exports the model. PyTorch's ONNX exporter
  cannot export `torch.fft`, so the exported graph computes the spectrogram's DFT as a matrix
  product. The export is checked against PyTorch before it is written.
