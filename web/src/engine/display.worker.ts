// The display engine, in a worker. It holds one recording at 2 kHz, as the detector hears it, and
// computes what the viewer asks for: spectrogram tiles, levels, the waveform, crops, playback
// audio and the box tools.
//
// Messages in: {id, op, args}, and {cancel: id} for a tile nobody wants any more. Out: {id, value}
// or {id, error}, and {sid, progress} while a recording is being read.
import { Resampler, Source2k } from "./pipeline.js";
import {
  binHz, envelope, halves, leafTile, levelsOf, loudnessDb, nFrames, pairMax, PAD_DB, Stft, TILE_W, waveBase,
  type Spec,
} from "./dsp.ts";
import { crop, grow, measure, type BoxGeom } from "./tools.ts";

const SR = 2000;
const BLOCK = 60 * SR;
const CACHED_LEVELS = 4; // tiles from this level up are kept, and built from their children
const PLAY_RATE = 8000; // browsers refuse to play 2 kHz audio
const MAX_PLAY_S = 120;

interface Recording {
  id: string;
  x: Float32Array;
  wave: Float32Array;
}

let rec: Recording | null = null;
let opens = 0; // a later open wins over one still reading
const stfts = new Map<string, Stft>();
const levelsBySpec = new Map<string, ReturnType<typeof levelsOf>>();
const tiles = new Map<string, Float32Array>(); // `${spec}|${level}|${index}`, level >= CACHED_LEVELS

const specKey = (s: Spec) => `${s.nfft}-${s.hop}-${s.window}-${s.pad}`;

function stftOf(spec: Spec) {
  const key = specKey(spec);
  if (!stfts.has(key)) stfts.set(key, new Stft(spec));
  return stfts.get(key)!;
}

function nLevels(frames: number) {
  let levels = 1;
  while (frames > TILE_W * 2 ** (levels - 1)) levels++;
  return levels;
}

const nTiles = (frames: number, level: number) => Math.ceil(frames / (TILE_W * 2 ** level));

function current() {
  if (!rec) throw new Error("no recording is open");
  return rec;
}

function levelsFor(spec: Spec) {
  const key = specKey(spec);
  if (!levelsBySpec.has(key)) levelsBySpec.set(key, levelsOf(current().x, stftOf(spec)));
  return levelsBySpec.get(key)!;
}

// ---------------------------------------------------------------- opening

async function open({ sid, file }: { sid: string; file: File }) {
  rec = null;
  tiles.clear();
  levelsBySpec.clear();
  jobs.length = 0;
  const ticket = ++opens;
  const superseded = () => {
    if (ticket !== opens) throw new Error("another recording was opened");
  };
  const source = await Source2k.open(file, BLOCK);
  superseded();
  const x = new Float32Array(source.length);
  const blocks = Math.ceil(source.length / BLOCK);
  for (let b = 0; b < blocks; b++) {
    const block = await source.block(b);
    superseded();
    x.set(block.subarray(0, Math.min(BLOCK, source.length - b * BLOCK)), b * BLOCK);
    postMessage({ sid, progress: (b + 1) / blocks });
  }
  rec = { id: sid, x, wave: waveBase(x) };
  return { sr: SR, n_samples: x.length, duration: x.length / SR, channels: 1,
           original_sr: source.audio.sampleRate, loudness_db: loudnessDb(x, SR) };
}

// ---------------------------------------------------------------- tiles

interface Job {
  id: number;
  spec: Spec;
  level: number;
  index: number;
  background: boolean;
}

const jobs: Job[] = [];
let busy = false;

const keyOf = (spec: Spec, level: number, index: number) => `${specKey(spec)}|${level}|${index}`;

/** A tile from cached pieces only (pair maxima of cached children), or null if one is missing. */
function assemble(spec: Spec, level: number, index: number): Float32Array | null {
  const stft = stftOf(spec);
  if (index >= nTiles(nFrames(current().x.length, spec), level)) {
    return new Float32Array(stft.bins * TILE_W).fill(PAD_DB);
  }
  const hit = tiles.get(keyOf(spec, level, index));
  if (hit || level === CACHED_LEVELS) return hit ?? null;
  const left = assemble(spec, level - 1, 2 * index);
  const right = left && assemble(spec, level - 1, 2 * index + 1);
  if (!left || !right) return null;
  const tile = pairMax(left, right, stft.bins);
  tiles.set(keyOf(spec, level, index), tile);
  return tile;
}

/** The first missing tile at CACHED_LEVELS under (level, index). */
function firstMissing(spec: Spec, level: number, index: number): number | null {
  if (index >= nTiles(nFrames(current().x.length, spec), level)) return null;
  if (tiles.has(keyOf(spec, level, index))) return null;
  if (level === CACHED_LEVELS) return index;
  return firstMissing(spec, level - 1, 2 * index) ?? firstMissing(spec, level - 1, 2 * index + 1);
}

/** One piece of work towards a tile (at most two leaf tiles, about a quarter of a second);
 *  the tile once it is done, else null. */
function work(job: Job): Float32Array | null {
  const { spec, level, index } = job;
  const stft = stftOf(spec);
  if (level < CACHED_LEVELS) return leafTile(current().x, stft, level, index);
  const ready = assemble(spec, level, index);
  if (ready) return ready;
  const i = firstMissing(spec, level, index)!;
  const x = current().x;
  tiles.set(keyOf(spec, CACHED_LEVELS, i),
            pairMax(leafTile(x, stft, CACHED_LEVELS - 1, 2 * i), leafTile(x, stft, CACHED_LEVELS - 1, 2 * i + 1),
                    stft.bins));
  return assemble(spec, level, index);
}

/** Runs one piece of tile work per task, newest urgent request first, so a cancel or a newer
 *  request is read between pieces. */
function pump() {
  if (busy || !jobs.length) return;
  busy = true;
  setTimeout(() => {
    busy = false;
    // A cancel, or another recording opened, may have taken the last job meanwhile.
    if (!jobs.length) return;
    const urgent = jobs.findLastIndex((j) => !j.background);
    const k = urgent >= 0 ? urgent : jobs.length - 1;
    const job = jobs[k];
    try {
      const tile = work(job);
      if (tile) {
        jobs.splice(k, 1);
        if (job.id >= 0) reply(job.id, halves(tile));
      }
    } catch (e) {
      jobs.splice(k, 1);
      if (job.id >= 0) postMessage({ id: job.id, error: String((e as Error)?.message ?? e) });
    }
    pump();
  });
}

/** Builds the whole pyramid in the background, so the overview needs no waiting later. */
function prebuild(spec: Spec) {
  const frames = nFrames(current().x.length, spec);
  jobs.unshift({ id: -1, spec, level: nLevels(frames) - 1, index: 0, background: true });
  pump();
}

// ---------------------------------------------------------------- messages

function reply(id: number, value: unknown) {
  const transfer = ArrayBuffer.isView(value) ? [value.buffer as ArrayBuffer] : [];
  postMessage({ id, value }, { transfer });
}

const ops: Record<string, (args: any) => unknown> = {
  open,
  meta: ({ spec }: { spec: Spec }) => {
    const frames = nFrames(current().x.length, spec);
    if (!frames) throw new Error("the recording is shorter than one spectrogram window");
    prebuild(spec);
    return { bins: stftOf(spec).bins, frames, tile_w: TILE_W, levels: nLevels(frames),
             hop_s: spec.hop / SR, bin_hz: binHz(spec, SR) };
  },
  levels: ({ spec }: { spec: Spec }) => levelsFor(spec),
  crop: ({ spec, g, w, h, flat }: { spec: Spec; g: BoxGeom; w: number; h: number; flat: boolean }) =>
    halves(crop(current().x, SR, stftOf(spec), g, w, h, flat ? levelsFor(spec).bin_median : undefined)),
  wave: ({ t0, t1, cols }: { t0: number; t1: number; cols: number }) =>
    envelope(current().x, current().wave, SR, t0, t1, cols),
  pcm: ({ t0, t1 }: { t0: number; t1: number }) => {
    if (!(t0 >= 0 && t0 < t1 && t1 - t0 <= MAX_PLAY_S)) throw new Error("bad playback span");
    const x = current().x;
    const start = Math.round(t0 * SR);
    const chunk = x.slice(start, Math.min(x.length, Math.round(t1 * SR)));
    if (!chunk.length) return { rate: PLAY_RATE, data: new Float32Array(0) };
    const up = new Resampler(chunk.length, SR, PLAY_RATE);
    return { rate: PLAY_RATE, data: up.run(Float64Array.from(chunk), 0, 0, up.nOut) };
  },
  /** The recording at 2 kHz, to be kept as its copy (recordings.copyFromViewer). */
  audio: () => current().x.slice(),
  grow: ({ spec, t, f, rt, rf }: { spec: Spec; t: number; f: number; rt?: number; rf?: number }) =>
    grow(current().x, SR, stftOf(spec), levelsFor(spec).bin_median, t, f, rt, rf),
  measure: ({ spec, g }: { spec: Spec; g: BoxGeom }) =>
    measure(current().x, SR, stftOf(spec), levelsFor(spec).bin_median, g),
};

onmessage = async ({ data }) => {
  if ("cancel" in data) {
    const k = jobs.findIndex((j) => j.id === data.cancel);
    if (k >= 0) jobs.splice(k, 1);
    return;
  }
  const { id, op, args } = data;
  if (op !== "open" && args.sid !== rec?.id) {
    // Asked about a recording that is no longer the one open (or not yet).
    postMessage({ id, error: "another recording is open" });
    return;
  }
  if (op === "tile") {
    jobs.push({ id, spec: args.spec, level: args.level, index: args.index, background: !!args.background });
    pump();
    return;
  }
  try {
    const value = await ops[op](args);
    if (value && typeof value === "object" && "data" in value && ArrayBuffer.isView((value as any).data)) {
      postMessage({ id, value }, { transfer: [(value as any).data.buffer] });
    } else {
      reply(id, value);
    }
  } catch (e) {
    postMessage({ id, error: String((e as Error)?.message ?? e) });
  }
};
