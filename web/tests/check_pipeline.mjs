// Runs web/src/engine/pipeline.js on one WAV file for tests/test_web.py, which compares the
// results with the Python package's:
//
//     node web/tests/check_pipeline.mjs narw_upcall.json RECORDING.wav OUT_DIR
//
// Writes OUT_DIR/signal_2k.f32 (the recording at 2 kHz, raw float32), OUT_DIR/table.txt (the
// selection table) and OUT_DIR/table.raventable (the same as a Raven Workbench table, naming the
// recording "~/" + its file name). The table comes from a stand-in model that tests/test_web.py computes too:
// frame k's probability is min(1, 10 * the largest |sample| among window samples
// [259 k, 259 k + 259)), in float32.
import { mkdirSync, openAsBlob, readFileSync, writeFileSync } from "node:fs";

import { basename, join } from "node:path";

import { detections, scanRecording, selectionTable, Source2k, workbenchTable } from "../src/engine/pipeline.js";

const FRAME_SPAN = 259;

const [configPath, wavPath, outDir] = process.argv.slice(2);
const cfg = JSON.parse(readFileSync(configPath, "utf8"));
const blob = await openAsBlob(wavPath);
mkdirSync(outDir, { recursive: true });

const hop = Math.round(cfg.hop_s * cfg.sample_rate);
const source = await Source2k.open(blob, hop);
const signal = new Float32Array(Math.ceil(source.length / hop) * hop);
for (let b = 0; b * hop < source.length; b++) signal.set(await source.block(b), b * hop);
writeFileSync(join(outDir, "signal_2k.f32"), Buffer.from(signal.buffer, 0, source.length * 4));

const nFrames = cfg.frame_start_s.length;
async function standIn(win) {
  const probs = new Float32Array(nFrames);
  for (let k = 0; k < nFrames; k++) {
    let peak = 0;
    for (let i = k * FRAME_SPAN; i < (k + 1) * FRAME_SPAN; i++) peak = Math.max(peak, Math.abs(win[i]));
    probs[k] = Math.min(1, 10 * peak);
  }
  return probs;
}
const { events, format, channel } = await scanRecording(blob, cfg, standIn);
const table = selectionTable(detections(events, cfg.tau), cfg, channel);
writeFileSync(join(outDir, "table.txt"), table);
writeFileSync(join(outDir, "table.raventable"), workbenchTable(table, `~/${basename(wavPath)}`, format));
