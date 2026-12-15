// The display's signal processing: real decibels, 0 dB = a full-scale sine, row 0 = the lowest
// frequency. The detector never sees any of this; it renders its own input
// (src/narw_detector/spectrogram.py).
//
// Pure functions on a Float32Array of samples, so tests/test_web_display.py runs them in Node.

export const TILE_W = 512;
export const PAD_DB = -200; // columns outside the recording

export interface Spec {
  nfft: number;
  hop: number;
  window: "hann" | "hamming" | "blackman";
  pad: number;
}

export const binsOf = (s: Spec) => (s.nfft * s.pad) / 2 + 1;
export const nFrames = (n: number, s: Spec) => Math.max(0, Math.floor((n - s.nfft) / s.hop) + 1);
export const binHz = (s: Spec, sr: number) => sr / (s.nfft * s.pad);
/** Centre of base frame `frame`, in seconds. */
export const frameTime = (frame: number, s: Spec, sr: number) => (frame * s.hop + s.nfft / 2) / sr;
/** The fractional base frame centred at `t` seconds. */
export const frameAt = (t: number, s: Spec, sr: number) => (t * sr - s.nfft / 2) / s.hop;

/** scipy.signal.get_window(name, n, fftbins=True): the periodic window. */
export function windowOf(name: Spec["window"], n: number) {
  const w = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const x = (2 * Math.PI * i) / n;
    w[i] = name === "hann" ? 0.5 - 0.5 * Math.cos(x)
      : name === "hamming" ? 0.54 - 0.46 * Math.cos(x)
      : 0.42 - 0.5 * Math.cos(x) + 0.08 * Math.cos(2 * x);
  }
  return w;
}

/** An in-place radix-2 complex FFT of one power-of-two size. */
class Fft {
  readonly n: number;
  readonly rev: Uint32Array;
  readonly cos: Float64Array;
  readonly sin: Float64Array;

  constructor(n: number) {
    this.n = n;
    if (n & (n - 1)) throw new Error(`FFT size ${n} is not a power of two`);
    const bits = Math.log2(n);
    this.rev = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      let r = 0;
      for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
      this.rev[i] = r;
    }
    this.cos = new Float64Array(n / 2);
    this.sin = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) {
      this.cos[i] = Math.cos((2 * Math.PI * i) / n);
      this.sin[i] = -Math.sin((2 * Math.PI * i) / n);
    }
  }

  run(re: Float64Array, im: Float64Array) {
    const { n, rev, cos, sin } = this;
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) {
        [re[i], re[j]] = [re[j], re[i]];
        [im[i], im[j]] = [im[j], im[i]];
      }
    }
    for (let size = 2; size <= n; size *= 2) {
      const half = size / 2;
      const step = n / size;
      for (let start = 0; start < n; start += size) {
        for (let k = 0; k < half; k++) {
          const a = start + k;
          const b = a + half;
          const wr = cos[k * step];
          const wi = sin[k * step];
          const tr = re[b] * wr - im[b] * wi;
          const ti = re[b] * wi + im[b] * wr;
          re[b] = re[a] - tr;
          im[b] = im[a] - ti;
          re[a] += tr;
          im[a] += ti;
        }
      }
    }
  }
}

/** Computes the dB of whole frames of one signal with one spec. */
export class Stft {
  readonly spec: Spec;
  readonly bins: number;
  private readonly fft: Fft;
  private readonly win: Float64Array;
  private readonly scale: number;
  private readonly re: Float64Array;
  private readonly im: Float64Array;

  constructor(spec: Spec) {
    this.spec = spec;
    this.bins = binsOf(spec);
    this.fft = new Fft(spec.nfft * spec.pad);
    this.win = windowOf(spec.window, spec.nfft);
    this.scale = 2 / this.win.reduce((a, b) => a + b, 0);
    this.re = new Float64Array(this.fft.n);
    this.im = new Float64Array(this.fft.n);
  }

  /** Base frames [first, first + count) of x -> out[bin * stride + col0 + i]; frames outside
   *  the signal are PAD_DB. */
  frames(x: Float32Array, first: number, count: number, out: Float32Array, stride: number, col0 = 0) {
    const { spec, bins, re, im, win, scale } = this;
    const total = nFrames(x.length, spec);
    for (let i = 0; i < count; i++) {
      const f = first + i;
      if (f < 0 || f >= total) {
        for (let b = 0; b < bins; b++) out[b * stride + col0 + i] = PAD_DB;
        continue;
      }
      re.fill(0);
      im.fill(0);
      const at = f * spec.hop;
      for (let k = 0; k < spec.nfft; k++) re[k] = x[at + k] * win[k];
      this.fft.run(re, im);
      for (let b = 0; b < bins; b++) {
        const mag = Math.sqrt(re[b] * re[b] + im[b] * im[b]);
        out[b * stride + col0 + i] = 20 * Math.log10(mag * scale + 1e-10);
      }
    }
  }
}

/** A tile at `level` < the cached levels: column c = the max over base frames
 *  [c 2^level, (c + 1) 2^level) of the tile's span, as float32 [bins x 512]. */
export function leafTile(x: Float32Array, stft: Stft, level: number, index: number) {
  const per = 1 << level;
  const span = TILE_W * per;
  const chunk = Math.min(span, 1024);
  const base = new Float32Array(stft.bins * chunk);
  const out = new Float32Array(stft.bins * TILE_W).fill(-Infinity);
  for (let a = 0; a < span; a += chunk) {
    stft.frames(x, index * span + a, chunk, base, chunk);
    for (let b = 0; b < stft.bins; b++) {
      for (let i = 0; i < chunk; i++) {
        const c = b * TILE_W + Math.floor((a + i) / per);
        const v = base[b * chunk + i];
        if (v > out[c]) out[c] = v;
      }
    }
  }
  return out;
}

/** Two child tiles side by side, halved in time by the max of each column pair. */
export function pairMax(left: Float32Array, right: Float32Array, bins: number) {
  const out = new Float32Array(bins * TILE_W);
  for (let b = 0; b < bins; b++) {
    for (let c = 0; c < TILE_W; c++) {
      const src = c < TILE_W / 2 ? left : right;
      const s = b * TILE_W + 2 * (c % (TILE_W / 2));
      out[b * TILE_W + c] = Math.max(src[s], src[s + 1]);
    }
  }
  return out;
}

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** A float's IEEE half-precision bits, rounded to nearest even (dB values never overflow). */
export function toHalf(v: number) {
  f32[0] = v;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 112;
  const mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    const m = mant | 0x800000;
    const shift = 14 - exp;
    let h = m >> shift;
    const rest = m & ((1 << shift) - 1);
    const halfway = 1 << (shift - 1);
    if (rest > halfway || (rest === halfway && h & 1)) h++;
    return sign | h;
  }
  let h = sign | (exp << 10) | (mant >> 13);
  const rest = mant & 0x1fff;
  if (rest > 0x1000 || (rest === 0x1000 && h & 1)) h++;
  return h;
}

export function halves(values: Float32Array) {
  const out = new Uint16Array(values.length);
  for (let i = 0; i < values.length; i++) out[i] = toHalf(values[i]);
  return out;
}

// ---------------------------------------------------------------- levels (levels.py)

const N_WINDOWS = 16;
const WINDOW_FRAMES = 512;
export const HIST = { lo: -160, step: 1, bins: 180 };
const PERCENTILES: [string, number][] = [["p01", 1], ["p05", 5], ["p25", 25], ["p50", 50],
  ["p75", 75], ["p95", 95], ["p99", 99], ["p999", 99.9]];

function windowStarts(frames: number) {
  if (frames <= N_WINDOWS * WINDOW_FRAMES) {
    return Array.from({ length: Math.ceil(frames / WINDOW_FRAMES) }, (_, i) => i * WINDOW_FRAMES);
  }
  // numpy.linspace(0, frames - WINDOW_FRAMES, N_WINDOWS).round(): halves go to even.
  const step = (frames - WINDOW_FRAMES) / (N_WINDOWS - 1);
  return Array.from({ length: N_WINDOWS }, (_, i) => {
    const v = i === N_WINDOWS - 1 ? frames - WINDOW_FRAMES : i * step;
    const r = Math.round(v);
    return r - v === 0.5 && r % 2 ? r - 1 : r;
  });
}

/** numpy.percentile's default (linear) on sorted values. */
function percentile(sorted: Float32Array, q: number) {
  const at = (q / 100) * (sorted.length - 1);
  const lo = Math.floor(at);
  const hi = Math.min(lo + 1, sorted.length - 1);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (at - lo);
}

function median(values: Float32Array) {
  const s = Float32Array.from(values).sort();
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** A frame whose samples are all equal: digital silence, as a recorder writes in a gap or on a
 *  channel with nothing connected. */
function constant(x: Float32Array, at: number, n: number) {
  for (let k = 1; k < n; k++) if (x[at + k] !== x[at]) return false;
  return true;
}

/** Where the noise floor sits, from base frames sampled evenly across the recording. Frames of
 *  digital silence are left out: they say nothing about the noise, and a recording with long
 *  stretches of them would be exposed for the silence (unless it is nothing but silence). */
export function levelsOf(x: Float32Array, stft: Stft) {
  const frames = nFrames(x.length, stft.spec);
  if (!frames) throw new Error("the recording is shorter than one spectrogram window");
  const starts = windowStarts(frames);
  const counts = starts.map((a) => Math.min(WINDOW_FRAMES, frames - a));
  const sampled = starts.flatMap((a, i) => Array.from({ length: counts[i] }, (_, j) => a + j));
  const sound = sampled.filter((f) => !constant(x, f * stft.spec.hop, stft.spec.nfft));
  const kept = sound.length ? sound : sampled;
  const n = kept.length;
  const db = new Float32Array(stft.bins * n);
  kept.forEach((f, col) => stft.frames(x, f, 1, db, n, col));
  const sorted = Float32Array.from(db).sort();
  const percentiles = Object.fromEntries(PERCENTILES.map(([k, q]) => [k, percentile(sorted, q)]));
  const hist = new Array(HIST.bins).fill(0);
  for (const v of db) {
    const k = Math.floor((v - HIST.lo) / HIST.step);
    hist[Math.min(HIST.bins - 1, Math.max(0, k))]++;
  }
  const binMedian = Array.from({ length: stft.bins }, (_, b) => median(db.subarray(b * n, (b + 1) * n)));
  return { floor_db: percentiles.p50, percentiles,
           hist: { lo: HIST.lo, step: HIST.step, counts: hist }, bin_median: binMedian };
}

/** How loud the recording usually is: the median, over its seconds, of each second's RMS in
 *  dBFS. Seconds of digital silence are left out; null if there is nothing else. Playback is set
 *  from it, because recorders differ by 25 dB and more. */
export function loudnessDb(x: Float32Array, sr: number): number | null {
  const rms: number[] = [];
  for (let at = 0; at + sr <= x.length; at += sr) {
    if (constant(x, at, sr)) continue;
    let s = 0;
    for (let k = at; k < at + sr; k++) s += x[k] * x[k];
    rms.push(Math.sqrt(s / sr));
  }
  if (!rms.length) return null;
  return 20 * Math.log10(median(Float32Array.from(rms)));
}

// ---------------------------------------------------------------- waveform (wave.py)

export const WAVE_BASE = 256; // samples per base column

/** The whole signal at WAVE_BASE samples per column: [min, max] pairs. The last column is
 *  padded with silence, as the samples past the end read. */
export function waveBase(x: Float32Array) {
  const n = Math.ceil(x.length / WAVE_BASE);
  const out = new Float32Array(2 * n);
  for (let c = 0; c < n; c++) {
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = c * WAVE_BASE; i < (c + 1) * WAVE_BASE; i++) {
      const v = i < x.length ? x[i] : 0;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    out[2 * c] = lo;
    out[2 * c + 1] = hi;
  }
  return out;
}

/** numpy's minimum/maximum.reduceat over [min, max] pairs: column j spans [starts[j],
 *  starts[j + 1]), or the one element at its start when that is empty; the last ends at
 *  edges[cols]. */
function reduceMinMax(pairs: Float32Array, edges: number[]) {
  const n = pairs.length / 2;
  const cols = edges.length - 1;
  const starts = edges.slice(0, cols).map((e) => Math.min(e, n - 1));
  const stop = Math.max(edges[cols], starts[cols - 1] + 1);
  const out = new Float32Array(2 * cols);
  for (let j = 0; j < cols; j++) {
    const a = starts[j];
    const b = j < cols - 1 ? starts[j + 1] : stop;
    let lo = pairs[2 * a];
    let hi = pairs[2 * a + 1];
    for (let i = a + 1; i < b; i++) {
      lo = Math.min(lo, pairs[2 * i]);
      hi = Math.max(hi, pairs[2 * i + 1]);
    }
    out[2 * j] = lo;
    out[2 * j + 1] = hi;
  }
  return out;
}

/** The waveform's [min, max] in `cols` columns over [t0, t1]; past the end is silence. */
export function envelope(x: Float32Array, base: Float32Array, sr: number, t0: number, t1: number, cols: number) {
  if ((t1 - t0) * sr / cols < WAVE_BASE) {
    const start = Math.round(t0 * sr);
    const n = Math.max(1, Math.round(t1 * sr) - start);
    const pairs = new Float32Array(2 * n);
    for (let i = 0; i < n; i++) pairs[2 * i] = pairs[2 * i + 1] = x[start + i] ?? 0;
    return reduceMinMax(pairs, Array.from({ length: cols + 1 }, (_, j) => Math.floor((j * n) / cols)));
  }
  const padded = new Float32Array(base.length + 2); // one silent column past the end
  padded.set(base);
  const n = base.length / 2;
  // numpy.linspace, then astype(int).
  const lo = (t0 * sr) / WAVE_BASE;
  const hi = (t1 * sr) / WAVE_BASE;
  const step = (hi - lo) / cols;
  const edges = Array.from({ length: cols + 1 }, (_, j) => Math.min(Math.trunc(j === cols ? hi : j * step + lo), n));
  return reduceMinMax(padded, edges);
}
