# The web app

The web app runs the detector in a web browser, on any operating system, with nothing to install:
<https://deep-voice.github.io/narw-detector/>. Choose recordings, and it makes Raven tables for
each recording, with one selection on each detected upcall. It also shows each
recording as a spectrogram you can scroll, zoom and play, with the detections on it, so you can
review them one by one.

The recordings stay on your computer. The detector runs inside the browser tab, and nothing is
uploaded. The page loads the model from this site and the ONNX Runtime Web library from the
jsDelivr CDN.

## Use

1. Drop WAV, FLAC or AIFF recordings, or a folder of them, on the page, or click *Choose
   recordings* or *Choose a folder*. Any sample rate works. One channel is read, the first with
   sound: a channel whose samples never change (a recorder's unused channel) is skipped, and the
   tables name the channel read. FLAC can be up to 24-bit. For other formats or encodings (MP3, or
   μ-law WAV, for example), convert the files to WAV, or use
   [`narw-detect`](../README.md#detect-upcalls).

   A recording from your computer is decoded by its scan, and the viewer would decode it again
   each time it opens (about 25 s for a 4-hour 48 kHz FLAC). So the scan also keeps a copy of it
   at 2 kHz (a 16-bit WAV file, about 14 MB an hour of audio, 58 MB for a 4-hour recording): the
   recording then opens in about a second, after a reload too. A recording whose scan was saved
   before (added again, for example) is not scanned again: its first opening makes the copy
   instead. A copy names the file it was made from, with its size and date, and is not used for
   a file that has changed since.

   In Chrome and Edge, a folder of recordings keeps the copies itself, in a `narw-detector`
   folder inside it, which mirrors the recordings' subfolders:
   `<folder>/narw-detector/<subfolders>/<recording>.2k.wav`. Open the folder again later, in any
   browser that can write to folders, and its recordings open in a second straight away. The
   app asks to edit the folder when you choose it with *Add folder*; for a dropped folder, or one
   that comes back after a reload, the browser asks at your next click. The recordings
   themselves are never changed, and the app skips its own `narw-detector` folders when it lists
   recordings. Where it cannot write (you said no, Firefox or Safari, a read-only or network
   drive, files added one by one), the copies are kept in the browser's storage for the page
   instead, up to 4 GB in all (about 280 hours); recordings past that open from the original.

   Or choose recordings from NOAA's public passive acoustic archive (*NOAA's archive*, below the
   list): browse its folders, or paste a `gs://noaa-passive-bioacoustic/...` path, and tick the
   recordings, or *Select the whole folder*. Each one is downloaded in full when its turn to be
   scanned comes (a 4-hour 64 kHz FLAC is about 450 MB). Removing a recording stops its download.
   Once scanned, a recording from the archive is kept at 2 kHz, as the viewer and the detector
   read it, in place of the original: a 4-hour recording is then 115 MB (a 15-minute Stellwagen
   recording, 10 channels at 2 kHz, goes from 36 MB to 7 MB), and it opens in about a second
   instead of a minute of decoding. The copy holds the samples exactly, so scanning it again gives
   the same table, and the tables still describe the original file.

   A folder can be hundreds of gigabytes, so recordings from the archive go through in chunks of
   up to 2 GB (recordings added later fill the last chunk first). The chunk under review keeps
   its audio on disk (in the browser's storage for the page), so its recordings open without a
   download, and the next chunk is scanned ahead while you review; later chunks wait. *Next
   chunk* (below the list), or opening a recording in a later chunk, deletes the audio of the
   chunks before it and moves on. Their tables and your verdicts are kept, and a recording whose
   audio was deleted is downloaded again if you open it. At most two chunks, 4 GB, are on disk at
   once, less once they are scanned.
2. The recordings are listed on the left and scanned one at a time; a recording from NOAA's
   archive is downloaded while the one before it is scanned. Each one shows its progress, then
   its number of upcalls and a download button for its table. *With calls* (above the list)
   lists only the recordings with calls, and the previous and next recording buttons (`[` and
   `]`) step through those. *Tables for* (below the list) chooses which Raven that button makes
   the table for. A file that cannot be read is marked,
   and the others go on. So is a FLAC file that was cut off (for example, a download that did
   not finish): the app says how much of it there is.
3. *Download all (.zip)* gives every table, for both Ravens, in one ZIP file, in the same folders as
   the recordings, with a reviewed table beside each recording you reviewed (see below). In Chrome
   and Edge, recordings added as a folder can instead have their tables written into that folder,
   with *Save tables in the folder* (only when you click it): they go into its `narw-detector`
   folder, beside the copies, as `<folder>/narw-detector/<subfolders>/<recording>.selections.txt`
   and `.raventable` (and the `.reviewed` pair). The browser asks for permission to edit the
   folder, and the app asks before replacing a table that is already there and differs. Raven
   finds the recording from such a table as from the ZIP's: it asks once for the recordings'
   folder. Firefox and Safari cannot write to your folders: unzip the ZIP file into the
   recordings' folder to put each table next to its recording.
4. Reloading or closing the page loses nothing: the list comes back as it was, with the
   recording that was open, the chunk under review and the audio already on disk. Every scan and
   every verdict is saved in the browser, by recording (and scans by model too). Recordings from
   a folder come back too; Chrome may first ask, with *Open again*, to read the folder. Files
   added one by one cannot be reopened by the page: add them again, and their scans and verdicts
   come back; the browser asks before you close or reload the page while there are any.
   A recording's × (when the pointer is on it) removes it from the list, and *Clear the list*
   (below the list) removes them all, after asking. Both delete the audio the browser keeps (the
   downloads from NOAA's archive and the 2 kHz copies in the browser's storage); the scans and
   verdicts stay, so a recording added again comes back with them. Neither touches your folders:
   the copies and tables in their `narw-detector` folders stay, and are used again next time
   (delete that folder to remove them). Files added one by one do not come back after a reload,
   so the next reload deletes their copies from the browser's storage.
   Clearing the site's data deletes all of it.

Each recording gets two tables with the same selections. Each selection spans one call in time,
with a fixed 50–250 Hz band (the detector does not measure frequency) and a `Confidence` column.

- `<recording>.selections.txt` is for Raven Pro: open the recording, then *File > Open Selection
  Table*.
- `<recording>.raventable` is for Raven Annotate (Raven Workbench): open it, and it opens the
  recording with the selections. A web page cannot know where a folder is on your computer, so
  the table names its recording `~/<folder>/<recording>`. The first time, Raven says the root
  path was not found: answer *Yes* and choose the folder the recording is in. Raven then saves
  the table with the real path.

The model reads 2 kHz audio, so a recording at another rate is resampled first, which takes
time too. The model runs in the browser tab on several processor cores: on an Apple M3 Pro, in
Chromium, ONNX Runtime chose 4 threads, which made the model 2.5 times faster than on one, and a
20-minute 2 kHz WAV took 1.9 s and 30 minutes of a 64 kHz NOAA FLAC recording 6.7 s. A browser
that does not allow a service worker (a private window, for example) runs it on one thread. Long
recordings work: a 4-hour 64 kHz FLAC recording showed in the viewer after about 35 s, while the
detector scanned it, and a 24-hour 2 kHz WAV was scanned and shown too.

## Review the detections

Click a recording in the list to show it. The spectrogram shows the recording at 2 kHz, as the
model hears it, so its frequency axis ends at 1 kHz. A recording that is still waiting is
scanned next. The detections are boxes on the spectrogram, the model's frame probabilities are
the line under it, and the strip at the bottom has a picture of each detection.

- Scroll to zoom in time (on the Hz axis, or with Shift, in frequency); drag the overview at the
  top to move. `J` and `K` fly to the next and previous detection.
- `A` accepts the selected detection and `X` rejects it; either moves on to the next. `1`–`9`
  label it. Drag on the spectrogram to mark a call the model missed, or double-click a call to
  box it from its energy.
- `Space` plays the selection, or from the cursor. Playback is twice as fast by default, which
  raises the pitch: an upcall at 100–200 Hz is hard to hear at its own pitch. Its volume is set
  from each recording's own level, since recorders differ by 25 dB and more; the slider beside
  the clock makes it louder or quieter.
- The *Models* tab has a threshold slider, from 0.4 to 0.99. It sets which detections are shown,
  and the call counts, the *With calls* filter and every table use it too. The browser remembers
  it; *Reset* goes back to the model's operating point (0.5926).
- *Reviewed table* (top right) downloads a table of the detections above the threshold, every
  detection you accepted or rejected, and your marks, with `Score`, `Status` (`accepted`,
  `rejected` or `unreviewed`), `Source` and `Notes` columns. Its `Tags` column holds each one's
  label. It is `<recording>.reviewed.selections.txt` or `<recording>.reviewed.raventable`, as
  *Tables for* is set; the ZIP file and *Save tables in the folder* give both.
- The *Display* tab sets the spectrogram's brightness and contrast (or drag the levels
  histogram), its colors and its FFT. `L` levels it automatically, from the noise floor; stretches
  of digital silence (samples that do not change) are left out.
- The *Call* tab measures the selected box: its peak frequency, its sweep (the median slope of
  its frequency contour, in Hz/s) and how far its peak is above the noise. It also labels the box: keys
  `1`–`9` pick from the list (upcall, possible, humpback, fin, gunshot and noise to start), *+ Add
  a label* adds one of your own, and the × on a label (shown on hover) takes it off the list. The
  browser remembers the list; a box keeps its label when the label leaves the list.
- `?` (or *How it works* on the start page) opens a short guide and lists every key, and `⌘K`
  (`Ctrl+K`) searches every action.
- *Report a bug* (top right) opens a GitHub issue, or an email (in Gmail, in the computer's email
  app, or copied to send from any other), with what the app knows filled in: its version, the
  browser, the recordings, the last messages it showed and its last errors.
  A recording from your computer is not named, since an issue is public.

Your review is kept in this browser (its local storage), under the file's name, size and date:
drop the same file again later and the review is back. Clearing the site's data deletes it.

The viewer keeps the recording it shows in memory, at 2 kHz: about 30 MB an hour. The
spectrogram's settings (FFT size, overlap, window, levels and colormap) are in the *Display* tab.
They change only the picture: the detector always reads its own spectrogram.

## How its results compare with narw-detect

The web app runs `narw-detect`'s steps: the same resampling to 2 kHz (scipy's `resample_poly`), 60 s
windows at a 30 s hop, event decoding, merging, threshold (0.5926) and table format. (At another
threshold set in the *Models* tab, its tables keep only the events at or above it.)
`tests/test_web.py` checks this: on WAV, FLAC and AIFF files of eleven encodings and sample rates,
with a stand-in for the network, the app's 2 kHz signal is within 1e-7 of the package's, its
selection tables are identical, and its Raven Workbench tables hold the same values. FLAC is decoded
by the app's own decoder (`web/src/engine/flac.js`); its samples are identical to libFLAC's (through
soundfile) on test files of each kind of FLAC frame, and on the first 30 minutes of a NOAA
recording. The AIFF reader's samples are identical to libsndfile's on AIFF and AIFF-C files of seven
encodings.

The network runs as an ONNX model (`narw-onnx`). Run by ONNX Runtime in Python, its frame
probabilities are within 1e-5 of PyTorch's on the demo recording. In the browser, ONNX Runtime's
WebAssembly build rounds differently, and they are within 9e-5. On the demo recording, the web
app finds the same 21 upcalls as `narw-detect`, with the same start and end times, and 3 of the
21 confidences differ by 0.0001. On 30 minutes of a 64 kHz NOAA FLAC recording, it finds the same
25 upcalls, and 1 confidence differs by 0.0001. So a confidence can differ from `narw-detect`'s in
the fourth decimal, and a detection whose confidence is within about 0.0001 of the threshold can
appear in one and not the other.

## Run it on your own computer

The app is built with [Vite](https://vite.dev/), which needs [Node.js](https://nodejs.org/) 24
or later. Export the model into `web/public/model/`, then start Vite's server:

```bash
uv run narw-onnx --model model/ --out web/public/model/
cd web
npm ci
npm run dev
```

Then open <http://localhost:5173>. `npm run build` writes the site to `web/dist/`, and
`npm test` runs the viewer's unit tests.

## Publish it

For maintainers. The workflow `.github/workflows/pages.yml` builds the app and publishes it to
GitHub Pages with the model downloaded from the release `v0.1.0`, on every push to `main` that
changes `web/`, or from the Actions tab (*Web app > Run workflow*).

1. Export the model, `uv run narw-onnx --model model/ --out web/public/model/`, and add
   `web/public/model/narw_upcall.onnx` and `web/public/model/narw_upcall.json` to the release
   `v0.1.0`.
2. In the repository's *Settings > Pages*, set *Source* to *GitHub Actions*.
3. Run the workflow.

## How it is built

A [React](https://react.dev/) app in TypeScript, built by Vite. The parts:

- `web/src/engine/`: the work, in two Web Workers, off the page's main thread.
  - `detector.worker.js`: loads the model and scans one recording at a time.
  - `pipeline.js`: reading WAV and AIFF files, resampling, the scan, decoding and the tables.
    Each part follows its Python counterpart in `src/narw_detector/`: change them together.
  - `flac.js`: FLAC decoding, frame by frame (RFC 9639). A browser's own decoder reads a whole
    file into memory at once, and Chromium's refuses sample rates below 3 kHz.
  - `display.worker.ts`, `dsp.ts` and `tools.ts`: the viewer's engine. It holds the recording
    on show at 2 kHz and computes the spectrogram in tiles of 512 columns (each column of a
    zoomed-out tile is the maximum of the columns under it, so a short call stays visible), the
    noise floor the levels start from, the waveform, playback audio (upsampled to 8 kHz: browsers
    do not play 2 kHz audio) and the box tools. `tests/test_web_display.py` checks it against
    NumPy and SciPy.
  - `api.ts`: what the viewer asks the engine for; `recordings.ts`: the list of recordings and
    the detector's queue; `folders.ts`: reading dropped or chosen files and folders, and writing
    the tables back into a folder (the File System Access API); `zip.js`: the ZIP file of all
    tables.
- `web/src/stage/`: the spectrogram, drawn with WebGL from the tiles, and the mouse.
- `web/src/panels/`: the rest of the page. `web/src/store.ts` holds its state and the review.
- `web/public/sw.js`: a service worker that adds the two headers (`Cross-Origin-Opener-Policy`
  and `Cross-Origin-Embedder-Policy`) that let ONNX Runtime use threads. GitHub Pages cannot
  send headers, so the page installs the service worker and loads once more under it.
- `src/narw_detector/onnxmodel.py` (`narw-onnx`): exports the model. PyTorch's ONNX exporter
  cannot export `torch.fft`, so the exported graph computes the spectrogram's DFT as a matrix
  product. The export is checked against PyTorch before it is written.
