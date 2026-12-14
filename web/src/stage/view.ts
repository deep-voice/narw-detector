// The camera: which seconds and Hz are on screen. It lives outside React because it changes every
// frame; panels that need it read it from the stage's draw loop.
import { clamp } from "../lib/geometry";

export interface Range {
  t0: number;
  t1: number;
  f0: number;
  f1: number;
}

const MIN_SPAN_S = 0.5;
const MIN_SPAN_HZ = 20;
/** A recording opens showing 0-1 kHz (all of it for the 2 kHz NEFSC files). */
const TOP_HZ = 1000;

export const view = {
  cur: { t0: 0, t1: 30, f0: 0, f1: 500 } as Range,
  target: { t0: 0, t1: 30, f0: 0, f1: 500 } as Range,
  duration: 30,
  nyquist: 1000,
  /** Where playback starts from when nothing is selected. */
  cursor: 0,
  dirty: true,

  reset(duration: number, nyquist: number) {
    this.duration = duration;
    this.nyquist = nyquist;
    this.cursor = 0;
    const r = { t0: 0, t1: Math.min(duration, 60), f0: 0, f1: Math.min(nyquist, TOP_HZ) };
    this.cur = { ...r };
    this.target = { ...r };
    this.dirty = true;
  },

  setTime(t0: number, t1: number, now = false) {
    const span = clamp(t1 - t0, Math.min(MIN_SPAN_S, this.duration), this.duration);
    const a = clamp(t0, 0, this.duration - span);
    this.target.t0 = a;
    this.target.t1 = a + span;
    if (now) {
      this.cur.t0 = this.target.t0;
      this.cur.t1 = this.target.t1;
    }
    this.dirty = true;
  },

  setFreq(f0: number, f1: number, now = false) {
    const span = clamp(f1 - f0, MIN_SPAN_HZ, this.nyquist);
    const a = clamp(f0, 0, this.nyquist - span);
    this.target.f0 = a;
    this.target.f1 = a + span;
    if (now) {
      this.cur.f0 = this.target.f0;
      this.cur.f1 = this.target.f1;
    }
    this.dirty = true;
  },

  /** Back to the band a recording opens at. */
  fitFreq() {
    this.setFreq(0, Math.min(this.nyquist, TOP_HZ));
  },

  /** The whole recording, at the opening band. */
  fit() {
    this.setTime(0, this.duration);
    this.fitFreq();
  },

  /** Zoom time by `k` (< 1 zooms in) keeping `tc` under the cursor. */
  zoomAt(tc: number, k: number) {
    const s0 = this.target.t1 - this.target.t0;
    const s = clamp(s0 * k, Math.min(MIN_SPAN_S, this.duration), this.duration);
    const a = tc - ((tc - this.target.t0) * s) / s0;
    this.setTime(a, a + s);
  },

  zoomFreqAt(fc: number, k: number) {
    const s0 = this.target.f1 - this.target.f0;
    const s = clamp(s0 * k, MIN_SPAN_HZ, this.nyquist);
    const a = fc - ((fc - this.target.f0) * s) / s0;
    this.setFreq(a, a + s);
  },

  panBy(seconds: number, now = false) {
    this.setTime(this.target.t0 + seconds, this.target.t1 + seconds, now);
  },

  /** Centre on a box with comfortable context around it. A box outside the frequency view brings
   * the view to it at the same zoom, or back to the opening band when it does not fit. */
  flyTo({ t0, t1, f0, f1 }: Range) {
    const span = clamp(Math.max(9, (t1 - t0) * 7), 0, this.duration);
    const c = (t0 + t1) / 2;
    this.setTime(c - span / 2, c + span / 2);
    this.cursor = t0;
    const fs = this.target.f1 - this.target.f0;
    if (f0 >= this.target.f0 && f1 <= this.target.f1) return;
    if (f1 - f0 > fs * 0.8) return this.fitFreq();
    const fc = (f0 + f1) / 2;
    this.setFreq(fc - fs / 2, fc + fs / 2);
  },

  /** Ease the camera toward its target. Returns true while still moving. */
  step(dtMs: number) {
    const k = 1 - Math.exp(-dtMs / 70);
    let moving = false;
    for (const key of ["t0", "t1", "f0", "f1"] as const) {
      const d = this.target[key] - this.cur[key];
      const span = key[0] === "t" ? this.target.t1 - this.target.t0 : this.target.f1 - this.target.f0;
      if (Math.abs(d) > span * 1e-4) {
        this.cur[key] += d * k;
        moving = true;
      } else this.cur[key] = this.target[key];
    }
    return moving;
  },
};
