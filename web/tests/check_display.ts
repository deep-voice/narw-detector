// Runs the viewer's display engine (web/src/engine/dsp.ts and tools.ts) for
// tests/test_web_display.py, which computes the same things with NumPy and SciPy:
//
//     node web/tests/check_display.ts SIGNAL.f32 ASK.json
//
// SIGNAL.f32 is the recording at 2 kHz, raw float32. ASK.json names the spectrogram settings and
// what to compute; the answers go to stdout as JSON, in the same order.
import { readFileSync } from "node:fs";

import { envelope, halves, leafTile, levelsOf, loudnessDb, pairMax, Stft, waveBase } from "../src/engine/dsp.ts";
import { crop, grow, measure } from "../src/engine/tools.ts";

const SR = 2000;
const [signalPath, askPath] = process.argv.slice(2);
const raw = readFileSync(signalPath);
const x = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
const ask = JSON.parse(readFileSync(askPath, "utf8"));
const stft = new Stft(ask.spec);
const levels = levelsOf(x, stft);
const base = waveBase(x);

console.log(JSON.stringify({
  tiles: ask.tiles.map(([level, index]: number[]) => Array.from(leafTile(x, stft, level, index))),
  pair: Array.from(pairMax(leafTile(x, stft, 0, 0), leafTile(x, stft, 0, 1), stft.bins)),
  levels,
  loudness: loudnessDb(x, SR),
  crops: ask.crops.map(([t0, t1, f0, f1, w, h, flat]: number[]) =>
    Array.from(crop(x, SR, stft, { t0, t1, f0, f1 }, w, h, flat ? levels.bin_median : undefined))),
  waves: ask.waves.map(([t0, t1, cols]: number[]) => Array.from(envelope(x, base, SR, t0, t1, cols))),
  grows: ask.grows.map(([t, f]: number[]) => grow(x, SR, stft, levels.bin_median, t, f)),
  measures: ask.measures.map(([t0, t1, f0, f1]: number[]) =>
    measure(x, SR, stft, levels.bin_median, { t0, t1, f0, f1 })),
  halves: Array.from(halves(Float32Array.from(ask.halves))),
}));
