// The measuring tools: crop a rectangle, grow a box from a click, measure what is inside a box.
// Grow and measure work on base-level dB with the recording's per-row median subtracted
// ("flattened"), so a steady hum or a sloping noise floor is not taken for a call.
import { frameAt, frameTime, nFrames, type Stft } from "./dsp.ts";

const MAX_CROP_PX = 1024;
const MAX_SPAN_S = 60;
const PEAK_T = 0.12;
const PEAK_F = 14; // default search radius for the peak around a click (s, Hz)
const REACH_T = 1.6;
const REACH_F = 170; // how far from that peak the region may grow (s, Hz)
const MIN_PEAK_DB = 12; // a click on less than this over the floor is a click on noise
const GROW_DB = 9;
const GROW_FRACTION = 0.42; // region threshold = floor + max(9 dB, 42% of the peak height)
const MIN_CELLS = 8;
const CONTOUR_DB = 8; // a frame joins the contour when its peak is this far over the floor,
const CONTOUR_SPAN_DB = 20; // and no further than this under the box's loudest frame

export interface BoxGeom {
  t0: number;
  t1: number;
  f0: number;
  f1: number;
}

/** Flattened base-level dB, [bins x n], for the frames from `first`. */
interface Patch {
  db: Float32Array;
  bins: number;
  n: number;
  first: number;
}

/** Whole cells with centres in [lo, hi], inside [0, n); never empty. Returns [start, stop). */
function cells(lo: number, hi: number, n: number): [number, number] {
  const a = Math.min(Math.max(Math.ceil(lo), 0), n - 1);
  const b = Math.min(Math.max(Math.floor(hi), a), n - 1);
  return [a, b + 1];
}

function median(values: Float32Array) {
  const s = Float32Array.from(values).sort();
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function loadPatch(x: Float32Array, sr: number, stft: Stft, binMedian: number[], tLo: number, tHi: number): Patch {
  const total = nFrames(x.length, stft.spec);
  const first = Math.max(0, Math.floor(frameAt(tLo, stft.spec, sr)));
  const last = Math.min(total - 1, Math.ceil(frameAt(tHi, stft.spec, sr)));
  if (last < first) throw new Error("that time range is outside the recording");
  const n = last - first + 1;
  const db = new Float32Array(stft.bins * n);
  stft.frames(x, first, n, db, n);
  for (let b = 0; b < stft.bins; b++) for (let i = 0; i < n; i++) db[b * n + i] -= binMedian[b];
  return { db, bins: stft.bins, n, first };
}

/** Bilinear resample of a time/frequency rectangle -> [h x w] dB, row 0 lowest. `binMedian`
 *  flattens it. Outside the recording is -200 (scipy's map_coordinates, order 1, "nearest"). */
export function crop(x: Float32Array, sr: number, stft: Stft, g: BoxGeom, w: number, h: number, binMedian?: number[]) {
  if (!(g.t0 < g.t1 && g.f0 < g.f1 && w >= 1 && h >= 1 && w <= MAX_CROP_PX && h <= MAX_CROP_PX)) {
    throw new Error(`need t0 < t1, f0 < f1 and 1 <= w, h <= ${MAX_CROP_PX}`);
  }
  if (g.t1 - g.t0 > MAX_SPAN_S) throw new Error(`a crop spans at most ${MAX_SPAN_S} s`);
  const { spec, bins } = stft;
  const cols = Array.from({ length: w }, (_, i) => frameAt(g.t0 + ((i + 0.5) * (g.t1 - g.t0)) / w, spec, sr));
  const hz = sr / (spec.nfft * spec.pad);
  const rows = Array.from({ length: h }, (_, j) => (g.f0 + ((j + 0.5) * (g.f1 - g.f0)) / h) / hz);
  const first = Math.floor(cols[0]);
  const n = Math.ceil(cols[w - 1]) - first + 1;
  const db = new Float32Array(bins * n);
  stft.frames(x, first, n, db, n);
  if (binMedian) for (let b = 0; b < bins; b++) for (let i = 0; i < n; i++) db[b * n + i] -= binMedian[b];
  const at = (b: number, i: number) => db[Math.min(bins - 1, Math.max(0, b)) * n + Math.min(n - 1, Math.max(0, i))];
  const out = new Float32Array(w * h);
  for (let j = 0; j < h; j++) {
    const r = rows[j];
    const r0 = Math.floor(r);
    const fr = r - r0;
    for (let i = 0; i < w; i++) {
      const c = cols[i] - first;
      const c0 = Math.floor(c);
      const fc = c - c0;
      out[j * w + i] = (1 - fr) * ((1 - fc) * at(r0, c0) + fc * at(r0, c0 + 1))
        + fr * ((1 - fc) * at(r0 + 1, c0) + fc * at(r0 + 1, c0 + 1));
    }
  }
  return out;
}

/** The box around the call under a click at (t, f), or null when there is nothing there. The
 *  click snaps to the loudest cell within rt seconds and rf Hz; the region grows from there. */
export function grow(x: Float32Array, sr: number, stft: Stft, binMedian: number[], t: number, f: number,
  rt = PEAK_T, rf = PEAK_F): BoxGeom | null {
  if (!(rt > 0 && rt <= REACH_T && rf > 0 && rf <= REACH_F)) {
    throw new Error(`need 0 < rt <= ${REACH_T} s and 0 < rf <= ${REACH_F} Hz`);
  }
  const p = loadPatch(x, sr, stft, binMedian, t - rt - REACH_T, t + rt + REACH_T);
  const floor = median(p.db);
  const hz = sr / (stft.spec.nfft * stft.spec.pad);
  const colsOf = (lo: number, hi: number) =>
    cells(frameAt(lo, stft.spec, sr) - p.first, frameAt(hi, stft.spec, sr) - p.first, p.n);
  const rowsOf = (lo: number, hi: number) => cells(lo / hz, hi / hz, p.bins);
  const [ra, rb] = rowsOf(f - rf, f + rf);
  const [ca, cb] = colsOf(t - rt, t + rt);
  let row = ra;
  let col = ca;
  for (let r = ra; r < rb; r++) {
    for (let c = ca; c < cb; c++) if (p.db[r * p.n + c] > p.db[row * p.n + col]) [row, col] = [r, c];
  }
  const height = p.db[row * p.n + col] - floor;
  if (height < MIN_PEAK_DB) return null;
  const peakT = frameTime(p.first + col, stft.spec, sr);
  const [ga, gb] = rowsOf(row * hz - REACH_F, row * hz + REACH_F);
  const [ha, hb] = colsOf(peakT - REACH_T, peakT + REACH_T);
  const level = floor + Math.max(GROW_DB, GROW_FRACTION * height);
  const loud = (r: number, c: number) => r >= ga && r < gb && c >= ha && c < hb && p.db[r * p.n + c] >= level;
  // The 8-connected region of loud cells holding the peak.
  const seen = new Uint8Array(p.bins * p.n);
  const stack = [row * p.n + col];
  seen[stack[0]] = 1;
  let size = 0;
  let [rLo, rHi, cLo, cHi] = [row, row, col, col];
  while (stack.length) {
    const k = stack.pop()!;
    const r = Math.floor(k / p.n);
    const c = k % p.n;
    size++;
    [rLo, rHi, cLo, cHi] = [Math.min(rLo, r), Math.max(rHi, r), Math.min(cLo, c), Math.max(cHi, c)];
    for (let dr = -1; dr <= 1; dr++) {
      for (let dc = -1; dc <= 1; dc++) {
        const [r2, c2] = [r + dr, c + dc];
        const k2 = r2 * p.n + c2;
        if (loud(r2, c2) && !seen[k2]) {
          seen[k2] = 1;
          stack.push(k2);
        }
      }
    }
  }
  if (size < MIN_CELLS) return null;
  const hopS = stft.spec.hop / sr;
  const duration = x.length / sr;
  return {
    t0: Math.max(0, frameTime(p.first + cLo, stft.spec, sr) - hopS),
    t1: Math.min(duration, frameTime(p.first + cHi, stft.spec, sr) + hopS),
    f0: Math.max(0, (rLo - 1.5) * hz),
    f1: Math.min(sr / 2, (rHi + 1.5) * hz),
  };
}

/** Peak, sweep rate, SNR and frequency contour of what is inside a box. */
export function measure(x: Float32Array, sr: number, stft: Stft, binMedian: number[], g: BoxGeom) {
  if (!(g.t0 < g.t1 && g.f0 < g.f1 && g.t1 - g.t0 <= MAX_SPAN_S)) {
    throw new Error(`need t0 < t1, f0 < f1 and a box of at most ${MAX_SPAN_S} s`);
  }
  const p = loadPatch(x, sr, stft, binMedian, g.t0 - REACH_T, g.t1 + REACH_T);
  const floor = median(p.db);
  const hz = sr / (stft.spec.nfft * stft.spec.pad);
  const [ra, rb] = cells(g.f0 / hz, g.f1 / hz, p.bins);
  const [ca, cb] = cells(frameAt(g.t0, stft.spec, sr) - p.first, frameAt(g.t1, stft.spec, sr) - p.first, p.n);
  const at = (r: number, c: number) => p.db[r * p.n + c];
  const times: number[] = [];
  const freqs: number[] = [];
  const peaks: number[] = [];
  for (let c = ca; c < cb; c++) {
    let r = ra;
    for (let k = ra; k < rb; k++) if (at(k, c) > at(r, c)) r = k;
    // The peak's sub-bin position, from its two frequency neighbours.
    let offset = 0;
    if (r > 0 && r < p.bins - 1) {
      const curve = at(r - 1, c) - 2 * at(r, c) + at(r + 1, c);
      if (curve < 0) offset = Math.min(0.5, Math.max(-0.5, (0.5 * (at(r - 1, c) - at(r + 1, c))) / curve));
    }
    times.push(frameTime(p.first + c, stft.spec, sr));
    freqs.push((r + offset) * hz);
    peaks.push(at(r, c));
  }
  const best = peaks.indexOf(Math.max(...peaks));
  // The loudest noise bin of a frame is often 8 dB over the floor; the second gate keeps those
  // frames out of a loud call's contour.
  const gate = Math.max(floor + CONTOUR_DB, peaks[best] - CONTOUR_SPAN_DB);
  const keep = peaks.map((v) => v > gate);
  const kt = times.filter((_, i) => keep[i]);
  const kf = freqs.filter((_, i) => keep[i]);
  return {
    peak_hz: freqs[best],
    peak_t: times[best],
    sweep_hz_s: slope(kt, kf),
    snr_db: peaks[best] - floor,
    contour: kt.map((t, i) => [Math.round(t * 1e4) / 1e4, Math.round(kf[i] * 1e4) / 1e4] as [number, number]),
  };
}

/** Hz per second, the Theil-Sen way: the median of the slopes between every two frames of the
 *  contour, so a few stray frames at the box's edges cannot tilt it. Null when fewer than two
 *  frames carry the contour. */
function slope(t: number[], f: number[]) {
  if (t.length < 2) return null;
  const slopes = new Float64Array((t.length * (t.length - 1)) / 2);
  let k = 0;
  for (let i = 0; i < t.length; i++) for (let j = i + 1; j < t.length; j++) slopes[k++] = (f[j] - f[i]) / (t[j] - t[i]);
  slopes.sort();
  const m = slopes.length >> 1;
  return slopes.length % 2 ? slopes[m] : (slopes[m - 1] + slopes[m]) / 2;
}
