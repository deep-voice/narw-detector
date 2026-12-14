// Pure geometry: how seconds, frames, pyramid levels and tiles map onto each other. The display
// engine (engine/dsp.ts, engine/display.worker.ts) implements the same formulas.

export const TILE_W = 512;

export interface SpecParams {
  nfft: number;
  hop: number;
  window: "hann" | "hamming" | "blackman";
  pad: number;
}

export interface SpecMeta {
  bins: number;
  frames: number;
  tile_w: number;
  levels: number;
  hop_s: number;
  bin_hz: number;
}

export interface TileRef {
  level: number;
  index: number;
  /** A fallback nobody is looking at yet: the engine computes it after everything else. */
  background?: boolean;
}

export const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));

export const specKey = (s: SpecParams) => `${s.nfft}-${s.hop}-${s.window}-${s.pad}`;

/** Seconds covered by one column at `level`. */
export const columnSeconds = (meta: SpecMeta, level: number) => meta.hop_s * 2 ** level;

/** Left edge and duration of a tile, in seconds. Frame i is centred at (i*hop + nfft/2)/sr. */
export function tileSpan(meta: SpecMeta, spec: SpecParams, sr: number, t: TileRef) {
  const col = columnSeconds(meta, t.level);
  const start = (spec.nfft / 2 - spec.hop / 2) / sr + t.index * TILE_W * col;
  return { start, dur: TILE_W * col };
}

/** The coarsest level whose columns are still no wider than one device pixel. */
export function levelFor(meta: SpecMeta, secondsPerPixel: number) {
  const ratio = secondsPerPixel / meta.hop_s;
  return clamp(Math.floor(Math.log2(Math.max(ratio, 1))), 0, meta.levels - 1);
}

export function tilesAtLevel(meta: SpecMeta, level: number) {
  return Math.max(1, Math.ceil(meta.frames / 2 ** level / TILE_W));
}

/** Tiles at `level` that intersect [t0, t1]. */
export function visibleTiles(
  meta: SpecMeta,
  spec: SpecParams,
  sr: number,
  level: number,
  t0: number,
  t1: number,
): TileRef[] {
  const first = tileSpan(meta, spec, sr, { level, index: 0 });
  const n = tilesAtLevel(meta, level);
  const a = clamp(Math.floor((t0 - first.start) / first.dur), 0, n - 1);
  const b = clamp(Math.floor((t1 - first.start) / first.dur), 0, n - 1);
  const out: TileRef[] = [];
  for (let index = a; index <= b; index++) out.push({ level, index });
  return out;
}

export const parentOf = (t: TileRef): TileRef => ({ level: t.level + 1, index: t.index >> 1 });

/** A "nice" tick step so that `span / step` is at most `maxTicks`. */
export function tickStep(span: number, maxTicks: number, steps: number[]) {
  return steps.find((s) => span / s <= maxTicks) ?? steps[steps.length - 1];
}

export const TIME_STEPS = [
  0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 1800, 3600, 7200, 14400,
];
export const FREQ_STEPS = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000];

/** 73.5 -> "1:13.50"; over an hour -> "1:01:13". `decimals` trims the fraction. */
export function fmtTime(t: number, decimals = 2) {
  t = Math.max(0, t);
  const h = Math.floor(t / 3600);
  const m = Math.floor((t - h * 3600) / 60);
  const s = t - h * 3600 - m * 60;
  const ss = (s < 10 ? "0" : "") + s.toFixed(decimals);
  return h ? `${h}:${m < 10 ? "0" : ""}${m}:${ss}` : `${m}:${ss}`;
}

/**
 * Recording start time from a file name, or null. Understands the stamps field recorders write:
 * 20211104T123000, 20211104_123000, 20211104123000 and SoundTrap's two-digit-year 211104123000.
 */
export function parseFileTime(name: string): Date | null {
  const long = name.match(/(?<!\d)(20\d{2})(\d{2})(\d{2})[T_-]?(\d{2})(\d{2})(\d{2})(?!\d)/);
  const short = name.match(/(?<!\d)(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(?!\d)/);
  const m = long ?? short;
  if (!m) return null;
  const year = long ? +m[1] : 2000 + +m[1];
  const [mo, d, h, mi, s] = [+m[2], +m[3], +m[4], +m[5], +m[6]];
  if (mo < 1 || mo > 12 || d < 1 || d > 31 || h > 23 || mi > 59 || s > 59) return null;
  return new Date(Date.UTC(year, mo - 1, d, h, mi, s));
}
