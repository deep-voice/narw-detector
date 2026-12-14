// The stage: every canvas, the draw loop and the pointer input. Imperative on purpose: the camera
// moves every frame and nothing here should wait on a React render.
import { api, type BoxGeom } from "../engine/api";
import { play, playTime, stop, tick } from "../audio/player";
import {
  clamp,
  fmtTime,
  FREQ_STEPS,
  levelFor,
  parentOf,
  tickStep,
  tilesAtLevel,
  tileSpan,
  TILE_W,
  TIME_STEPS,
  visibleTiles,
  type TileRef,
} from "../lib/geometry";
import { buildLut, HALF } from "../lib/pixels";
import { measureNow } from "../measure";
import {
  addMark,
  app,
  boxesOf,
  editBox,
  growAt,
  provisionalLevel,
  select,
  selected,
  setTau,
  tauOf,
  useApp,
  type Box,
} from "../store";
import { Renderer, type DrawTile } from "./gl";
import { TileStore } from "./tiles";

/** The median dB of a tile, past-the-end columns (-200) left out: the same statistic as the
 * engine's `floor_db`, over one tile instead of the recording's sampled windows. */
function floorOf(data: Uint16Array) {
  const db: number[] = [];
  for (let i = 0; i < data.length; i += 7) {
    const v = HALF[data[i]];
    if (v > -150) db.push(v);
  }
  db.sort((a, b) => a - b);
  return db.length ? db[db.length >> 1] : null;
}
import { view } from "./view";

const C = {
  amber: "#FBBF24", green: "#4ADE80", rose: "#FB7185", slate: "#64748B", aqua: "#5CE1E6",
  violet: "#C4B5FD", fg: "#E9EEF7", muted: "#8C9BB5", dim: "#5A6A85", line: "#223049", ink: "#05080F",
};
const MONO = '500 11px "JetBrains Mono", ui-monospace, monospace';
const BG = "rgba(5,8,15,";

export const colorOf = (b: Box) =>
  b.src === "ref" ? (b.color ?? C.violet) : b.status === "ok" && b.src === "model" ? C.green : b.status === "no" ? C.slate : C.amber;

export interface StageEls {
  wrap: HTMLDivElement;
  gl: HTMLCanvasElement;
  fx: HTMLCanvasElement;
  ov: HTMLCanvasElement;
  wave: HTMLCanvasElement;
  score: HTMLCanvasElement;
  ruler: HTMLCanvasElement;
  hud: HTMLDivElement;
  zoom: HTMLSpanElement;
  bar: HTMLDivElement;
  clock: HTMLElement | null;
}

/** The frequency axis: the strip of Hz labels down the left edge of the spectrogram. Scroll there
 * to zoom frequency, drag to pan it, double-click to reset it. */
const AXIS_W = 64;

type Drag =
  | { k: "pan"; x: number; t0: number; t1: number }
  | { k: "fpan"; y: number; f0: number; f1: number }
  | { k: "edge"; edge: "t0" | "t1" | "f0" | "f1"; box: Box; geom: BoxGeom }
  | { k: "draw"; t: number; f: number; t2: number; f2: number; x: number; y: number; moved: boolean };

export class Controller {
  private renderer: Renderer;
  private tiles: TileStore | null = null;
  private lutName = "";
  private lut = buildLut("magma");
  private medianOf: unknown = null;
  private W = 1;
  private H = 1;
  private dpr = Math.min(2, window.devicePixelRatio || 1);
  private mouse: { x: number; y: number } | null = null;
  private drag: Drag | null = null;
  private hover: string | null = null;
  private raf = 0;
  private last = performance.now();
  private flashes = new Map<string, number>();
  private seen = new Map<string, number>();
  private animUntil = 0;
  private level = 0;
  private waveData: { t0: number; t1: number; data: Float32Array } | null = null;
  private waveBusy = false;
  private waveScale = { sid: "", amp: 0.1 };
  private ovImage: HTMLCanvasElement = document.createElement("canvas");
  private ovKey = "";
  private unsub: () => void;
  private cleanup: (() => void)[] = [];

  constructor(private el: StageEls) {
    this.renderer = new Renderer(el.gl);
    this.unsub = useApp.subscribe(() => (view.dirty = true));
    this.bind();
    const ro = new ResizeObserver(() => (view.dirty = true));
    ro.observe(el.wrap.parentElement!);
    this.cleanup.push(() => ro.disconnect());
    this.raf = requestAnimationFrame(this.frame);
  }

  dispose() {
    cancelAnimationFrame(this.raf);
    this.unsub();
    this.tiles?.dispose();
    for (const f of this.cleanup) f();
  }

  flash(id: string) {
    this.flashes.set(id, performance.now());
    this.animUntil = performance.now() + 500;
    view.dirty = true;
  }

  // ---------- coordinates (CSS pixels) ----------
  private x = (t: number) => ((t - view.cur.t0) / (view.cur.t1 - view.cur.t0)) * this.W;
  private t = (x: number) => view.cur.t0 + (x / this.W) * (view.cur.t1 - view.cur.t0);
  private y = (f: number) => this.H - ((f - view.cur.f0) / (view.cur.f1 - view.cur.f0)) * this.H;
  private f = (y: number) => view.cur.f0 + ((this.H - y) / this.H) * (view.cur.f1 - view.cur.f0);

  private fit(cv: HTMLCanvasElement) {
    const r = cv.parentElement!.getBoundingClientRect();
    const w = Math.max(1, Math.round(r.width));
    const h = Math.max(1, Math.round(r.height));
    if (cv.width !== w * this.dpr || cv.height !== h * this.dpr) {
      cv.width = w * this.dpr;
      cv.height = h * this.dpr;
    }
    const c = cv.getContext("2d")!;
    c.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    return { c, w, h };
  }

  // ---------- frame ----------
  private frame = (now: number) => {
    const dt = Math.min(50, now - this.last);
    this.last = now;
    const moving = view.step(dt);
    const s = app();
    const pt = playTime();
    if (pt !== null) {
      tick();
      const span = view.target.t1 - view.target.t0;
      if (pt > view.target.t1 - span * 0.06 && view.target.t1 < view.duration - 0.01)
        view.setTime(pt - span * 0.1, pt + span * 0.9);
    }
    if (view.dirty || moving || pt !== null || s.job || now < this.animUntil) {
      view.dirty = false;
      this.drawSpectrogram();
      this.drawOverlay(now);
      this.drawOverview();
      this.drawWave();
      this.drawScore();
      this.drawRuler();
      this.placeBar();
      this.readouts();
    }
    this.raf = requestAnimationFrame(this.frame);
  };

  // ---------- spectrogram ----------
  private drawSpectrogram() {
    const s = app();
    const r = this.el.wrap.getBoundingClientRect();
    this.W = Math.max(1, Math.round(r.width));
    this.H = Math.max(1, Math.round(r.height));
    const width = this.W * this.dpr;
    const height = this.H * this.dpr;
    const { source, meta, spec, disp, levels } = s;
    if (this.lutName !== disp.cmap) {
      this.lutName = disp.cmap;
      this.lut = buildLut(disp.cmap);
      this.renderer.setLut(this.lut);
    }
    if (!source || !meta) {
      this.tiles?.dispose();
      this.tiles = null;
      this.renderer.draw([], { width, height, v0: 0, v1: 1, loDb: 0, hiDb: 1, flat: false, base: 0 });
      return;
    }
    if (!this.tiles?.matches(source.sid, spec)) {
      this.tiles?.dispose();
      this.tiles = new TileStore(source.sid, spec, meta.bins);
      let exposed = false;
      this.tiles.onLoad = (tile) => {
        view.dirty = true;
        // Until the whole recording's levels arrive, expose on the first tile's noise floor, so
        // the picture shows at once instead of waiting seconds for a remote file's level samples.
        if (!exposed && !tile.background) {
          exposed = true;
          provisionalLevel(floorOf(tile.data));
        }
      };
      this.tiles.onEvict = (t) => this.renderer.free(t);
      this.ovKey = "";
    }
    if (levels && this.medianOf !== levels) {
      this.medianOf = levels;
      this.renderer.setMedian(Float32Array.from(levels.bin_median));
    }
    const v = view.cur;
    const top = meta.levels - 1;
    const level = (this.level = levelFor(meta, (v.t1 - v.t0) / width));
    const vis = visibleTiles(meta, spec, source.sr, level, v.t0, v.t1);
    const px = (t: number) => ((t - v.t0) / (v.t1 - v.t0)) * width;
    const draws: DrawTile[] = [];
    for (const ref of vis) {
      const span = tileSpan(meta, spec, source.sr, ref);
      const x0 = px(span.start);
      const x1 = px(span.start + span.dur);
      const tile = this.tiles.get(ref);
      if (tile) draws.push({ tile, x0, x1, u0: 0, u1: 1 });
      else {
        const anc = this.tiles.ancestor(ref, top);
        if (!anc) continue;
        const a = tileSpan(meta, spec, source.sr, anc);
        const u0 = (span.start - a.start) / a.dur;
        draws.push({ tile: anc, x0, x1, u0, u1: u0 + span.dur / a.dur });
      }
    }
    this.tiles.want(this.wanted(vis, level, top, tilesAtLevel(meta, level)));
    const vOf = (f: number) => (f / meta.bin_hz + 0.5) / meta.bins;
    this.renderer.draw(draws, {
      width, height, v0: vOf(v.f0), v1: vOf(v.f1), loDb: disp.loDb, hiDb: disp.hiDb,
      flat: disp.flat && !!levels, base: levels?.floor_db ?? 0,
    });
  }

  /** What to load, most urgent first: what is on screen, its neighbours, then coarser levels. */
  private wanted(vis: TileRef[], level: number, top: number, count: number) {
    const out = new Map<string, TileRef>();
    const add = (t: TileRef) => out.set(`${t.level}/${t.index}`, t);
    vis.forEach(add);
    if (vis.length) {
      const lo = vis[0].index - 1;
      const hi = vis[vis.length - 1].index + 1;
      if (lo >= 0) add({ level, index: lo });
      if (hi < count) add({ level, index: hi });
    }
    // Coarser fallbacks and the overview cover far more audio than the screen: background work.
    for (let t of vis) while (t.level < top) add({ ...(t = parentOf(t)), background: true });
    add({ level: top, index: 0, background: true });
    return [...out.values()];
  }

  /** dB under a point, from whatever tile is loaded there, or null. */
  private dbAt(t: number, f: number): number | null {
    const { source, meta, spec } = app();
    if (!source || !meta || !this.tiles) return null;
    const row = clamp(Math.round(f / meta.bin_hz), 0, meta.bins - 1);
    for (let level = this.level; level < meta.levels; level++) {
      const first = tileSpan(meta, spec, source.sr, { level, index: 0 });
      const index = Math.floor((t - first.start) / first.dur);
      const tile = index >= 0 ? this.tiles.get({ level, index }) : undefined;
      if (!tile) continue;
      const col = clamp(Math.floor(((t - first.start - index * first.dur) / first.dur) * TILE_W), 0, TILE_W - 1);
      return HALF[tile.data[row * TILE_W + col]];
    }
    return null;
  }

  // ---------- overlay: boxes, axes, cursors ----------
  private chip(c: CanvasRenderingContext2D, text: string, x: number, y: number, color: string) {
    c.font = MONO;
    const w = c.measureText(text).width + 12;
    x = clamp(x, 4, this.W - w - 4);
    y = Math.max(4, y);
    c.fillStyle = BG + ".86)";
    c.beginPath();
    c.roundRect(x, y, w, 18, 5);
    c.fill();
    c.fillStyle = color;
    c.textBaseline = "middle";
    c.fillText(text, x + 6, y + 9.5);
  }

  private geomOf(b: Box): BoxGeom {
    return this.drag?.k === "edge" && this.drag.box.id === b.id ? this.drag.geom : b;
  }

  private drawBox(c: CanvasRenderingContext2D, b: Box, now: number, isSel: boolean) {
    const g = this.geomOf(b);
    const ref = b.src === "ref";
    const ex = ref ? 3 : 0;
    const x0 = this.x(g.t0) - ex;
    const x1 = this.x(g.t1) + ex;
    if (x1 < -30 || x0 > this.W + 30) return;
    const yt = this.y(g.f1) - ex;
    const yb = this.y(g.f0) + ex;
    const isHov = b.id === this.hover;
    const col = colorOf(b);
    if (!this.seen.has(b.id)) this.seen.set(b.id, app().job ? now : 0);
    const age = clamp((now - this.seen.get(b.id)!) / 320, 0, 1);
    const ease = 1 - (1 - age) ** 3;
    if (age < 1) this.animUntil = Math.max(this.animUntil, now + 50);
    c.save();
    c.globalAlpha = (b.below ? 0.25 : b.status === "no" ? 0.55 : ref && b.pair && !isSel && !isHov ? 0.8 : 1) * ease;
    c.strokeStyle = col;
    c.lineWidth = isSel || isHov ? 2 : ref ? 1.2 : 1.5;
    if (b.src === "user") c.setLineDash([5, 4]);
    const grow = (1 - ease) * 10;
    const a = x0 - grow;
    const z = x1 + grow;
    const tk = Math.min(7, (z - a) / 3);
    // Brackets and a top bar, never a fill: a box must not hide the call it points at.
    c.beginPath();
    c.moveTo(a + tk, yt); c.lineTo(a, yt); c.lineTo(a, yb); c.lineTo(a + tk, yb);
    c.moveTo(z - tk, yt); c.lineTo(z, yt); c.lineTo(z, yb); c.lineTo(z - tk, yb);
    c.stroke();
    if (!b.below && !ref && b.status !== "no") {
      c.lineWidth = 3;
      c.beginPath(); c.moveTo(a, yt - 1); c.lineTo(z, yt - 1); c.stroke();
    }
    c.setLineDash([]);
    if (isSel) {
      c.globalAlpha = 0.4;
      c.lineWidth = 1;
      c.strokeRect(a, yt, z - a, yb - yt);
      c.globalAlpha = 1;
      c.fillStyle = C.fg;
      for (const [hx, hy] of [[a, (yt + yb) / 2], [z, (yt + yb) / 2], [(a + z) / 2, yt], [(a + z) / 2, yb]])
        c.fillRect(hx - 3, hy - 3, 6, 6);
    }
    const fl = (now - (this.flashes.get(b.id) ?? -1e9)) / 420;
    if (fl < 1) {
      c.globalAlpha = (1 - fl) * 0.9;
      c.lineWidth = 2;
      c.strokeStyle = b.status === "ok" ? C.green : b.status === "no" ? C.rose : C.fg;
      const e = fl * 16;
      c.beginPath(); c.roundRect(a - e, yt - e, z - a + 2 * e, yb - yt + 2 * e, 4 + e); c.stroke();
    }
    c.restore();
    if (isSel || isHov) {
      const what = ref
        ? `${b.model} ${b.score.toFixed(2)}${b.pair ? "" : " · this model only"}`
        : `${b.src === "user" ? "marked" : b.score.toFixed(2)} · ${b.label}` +
          (b.status === "ok" && b.src === "model" ? " · accepted" : b.status === "no" ? " · rejected" : "");
      this.chip(c, what, a, yt - 24, col);
    } else if (!b.below && z - a > 30 && b.src === "model") {
      c.globalAlpha = ease * (b.status === "no" ? 0.6 : 1);
      c.fillStyle = col;
      c.beginPath(); c.roundRect(a - 1, yt - 17, 37, 15, [4, 4, 0, 0]); c.fill();
      c.font = '600 10.5px "JetBrains Mono", ui-monospace, monospace';
      c.fillStyle = C.ink;
      c.textBaseline = "middle";
      c.fillText(b.score.toFixed(2), a + 4, yt - 9);
      c.globalAlpha = 1;
    }
  }

  private drawOverlay(now: number) {
    const { c } = this.fit(this.el.fx);
    const s = app();
    const { W, H } = this;
    if (!s.source) return;
    const fs = view.cur.f1 - view.cur.f0;
    const step = tickStep(fs, 8, FREQ_STEPS);
    c.font = MONO;
    c.textBaseline = "middle";
    for (let f = Math.ceil(view.cur.f0 / step) * step; f <= view.cur.f1; f += step) {
      const y = this.y(f);
      if (y < 8 || y > H - 8) continue;
      c.fillStyle = "rgba(255,255,255,.07)";
      c.fillRect(0, Math.round(y), W, 1);
      const text = f >= 1000 ? `${f / 1000} kHz` : `${f} Hz`;
      const w = c.measureText(text).width;
      c.fillStyle = BG + ".7)";
      c.beginPath(); c.roundRect(6, y - 9, w + 10, 18, 5); c.fill();
      c.fillStyle = C.muted;
      c.fillText(text, 11, y + 0.5);
    }
    const boxes = boxesOf(s);
    const sel = selected(s);
    if (sel) {
      // Dim everything outside the selected call's neighbourhood; the call itself is untouched.
      const g = this.geomOf(sel);
      c.fillStyle = BG + ".34)";
      const a = this.x(g.t0 - 0.6);
      const b = this.x(g.t1 + 0.6);
      if (a > 0) c.fillRect(0, 0, a, H);
      if (b < W) c.fillRect(b, 0, W - b, H);
    }
    for (const b of boxes) if (b.id !== s.sel && b.id !== this.hover && b.t1 >= view.cur.t0 && b.t0 <= view.cur.t1) this.drawBox(c, b, now, false);
    const hov = this.hover && this.hover !== s.sel ? boxes.find((b) => b.id === this.hover) : null;
    if (hov) this.drawBox(c, hov, now, false);
    if (sel) {
      this.drawBox(c, sel, now, true);
      if (s.lay.contour && this.drag?.k !== "edge") this.drawContour(c, sel);
    }
    const d = this.drag;
    if (d?.k === "draw" && d.moved) {
      const x0 = this.x(Math.min(d.t, d.t2));
      const x1 = this.x(Math.max(d.t, d.t2));
      const y0 = this.y(Math.max(d.f, d.f2));
      const y1 = this.y(Math.min(d.f, d.f2));
      c.strokeStyle = C.fg;
      c.lineWidth = 1.5;
      c.setLineDash([5, 4]);
      c.strokeRect(x0, y0, x1 - x0, y1 - y0);
      c.setLineDash([]);
      this.chip(c, `${Math.abs(d.t2 - d.t).toFixed(2)} s · ${Math.round(Math.abs(d.f2 - d.f))} Hz`, x0, y0 - 24, C.fg);
    }
    if (s.lay.slice) this.drawSlice(c);
    if (this.mouse && !d) {
      c.fillStyle = "rgba(255,255,255,.16)";
      c.fillRect(Math.round(this.mouse.x), 0, 1, H);
      c.fillRect(0, Math.round(this.mouse.y), W, 1);
    }
    this.playhead(c, H);
  }

  private playhead(c: CanvasRenderingContext2D, h: number) {
    const pt = playTime();
    c.fillStyle = C.aqua;
    c.globalAlpha = pt === null ? 0.55 : 1;
    if (pt !== null) {
      c.shadowColor = C.aqua;
      c.shadowBlur = 10;
    }
    c.fillRect(this.x(pt ?? view.cursor) - 0.75, 0, 1.5, h);
    c.shadowBlur = 0;
    c.globalAlpha = 1;
  }

  private drawContour(c: CanvasRenderingContext2D, b: Box) {
    const m = measureNow(b);
    const meta = app().meta;
    if (!m || !meta) return;
    const pxPerPoint = (meta.hop_s / (view.cur.t1 - view.cur.t0)) * this.W;
    const stride = Math.max(1, Math.ceil(5 / pxPerPoint));
    c.fillStyle = "#fff";
    c.globalAlpha = 0.9;
    for (let k = 0; k < m.contour.length; k += stride) {
      c.beginPath();
      c.arc(this.x(m.contour[k][0]), this.y(m.contour[k][1]), 1.5, 0, 6.3);
      c.fill();
    }
    c.globalAlpha = 1;
  }

  /** The power spectrum at the cursor, drawn down the right edge. */
  private drawSlice(c: CanvasRenderingContext2D) {
    const { disp, levels, meta } = app();
    const { W, H } = this;
    const ts = this.mouse && !this.drag ? this.t(this.mouse.x) : (playTime() ?? view.cursor);
    c.fillStyle = BG + ".6)";
    c.fillRect(W - 56, 0, 56, H);
    if (!meta) return;
    c.beginPath();
    c.moveTo(W, H);
    for (let y = H; y >= 0; y -= 2) {
      const f = this.f(y);
      let db = this.dbAt(ts, f) ?? disp.loDb;
      if (disp.flat && levels) db += levels.floor_db - levels.bin_median[clamp(Math.round(f / meta.bin_hz), 0, meta.bins - 1)];
      c.lineTo(W - 4 - clamp((db - disp.loDb) / (disp.hiDb - disp.loDb), 0, 1) * 46, y);
    }
    c.lineTo(W, 0);
    c.closePath();
    c.fillStyle = "rgba(92,225,230,.2)";
    c.fill();
    c.strokeStyle = C.aqua;
    c.lineWidth = 1;
    c.stroke();
  }

  // ---------- overview ----------
  private renderOverview(w: number, h: number) {
    const { source, meta, disp, levels } = app();
    const top = meta && this.tiles?.get({ level: meta.levels - 1, index: 0 });
    const key = `${source?.sid}|${top ? 1 : 0}|${disp.loDb}|${disp.hiDb}|${disp.cmap}|${disp.flat}|${w}|${h}|${view.target.f0}|${view.target.f1}`;
    if (key === this.ovKey) return;
    this.ovKey = key;
    this.ovImage.width = w;
    this.ovImage.height = h;
    const c = this.ovImage.getContext("2d")!;
    if (!top || !meta) return;
    const img = c.createImageData(w, h);
    const cols = Math.min(TILE_W, meta.frames / 2 ** (meta.levels - 1));
    const scale = 255 / (disp.hiDb - disp.loDb);
    for (let y = 0; y < h; y++) {
      const f = view.target.f1 - ((y + 0.5) / h) * (view.target.f1 - view.target.f0);
      const row = clamp(Math.round(f / meta.bin_hz), 0, meta.bins - 1);
      const lift = disp.flat && levels ? levels.floor_db - levels.bin_median[row] : 0;
      for (let x = 0; x < w; x++) {
        const c0 = Math.floor((x / w) * cols);
        const c1 = Math.max(c0 + 1, Math.floor(((x + 1) / w) * cols));
        let m = -300;
        for (let k = c0; k < c1; k++) m = Math.max(m, HALF[top.data[row * TILE_W + k]]);
        const u = clamp(((m + lift - disp.loDb) * scale) | 0, 0, 255) * 4;
        const o = (y * w + x) * 4;
        img.data[o] = this.lut[u];
        img.data[o + 1] = this.lut[u + 1];
        img.data[o + 2] = this.lut[u + 2];
        img.data[o + 3] = 255;
      }
    }
    c.putImageData(img, 0, 0);
  }

  private drawOverview() {
    const { c, w, h } = this.fit(this.el.ov);
    const s = app();
    if (!s.source) return;
    this.renderOverview(Math.min(1400, w), h - 7);
    c.drawImage(this.ovImage, 0, 0, w, h - 7);
    const X = (t: number) => (t / view.duration) * w;
    for (const b of boxesOf(s)) {
      if (b.src === "ref" && b.pair) continue;
      c.fillStyle = colorOf(b);
      c.globalAlpha = b.below ? 0.3 : 1;
      c.fillRect(X(b.t0), h - 5, Math.max(2, X(b.t1) - X(b.t0)), 5);
    }
    c.globalAlpha = 1;
    const a = X(view.cur.t0);
    const b = X(view.cur.t1);
    c.fillStyle = BG + ".6)";
    c.fillRect(0, 0, a, h - 7);
    c.fillRect(b, 0, w - b, h - 7);
    c.strokeStyle = C.fg;
    c.lineWidth = 1.5;
    c.beginPath(); c.roundRect(a + 0.75, 0.75, Math.max(4, b - a - 1.5), h - 8.5, 4); c.stroke();
    if (s.job) {
      c.fillStyle = C.amber;
      c.fillRect(s.job.progress * w, 0, 2, h);
    }
    c.fillStyle = C.aqua;
    c.fillRect(X(playTime() ?? view.cursor) - 0.5, 0, 1.5, h);
  }

  // ---------- waveform ----------
  private async loadWave(cols: number) {
    const { source } = app();
    if (!source || this.waveBusy) return;
    this.waveBusy = true;
    try {
      if (this.waveScale.sid !== source.sid) {
        // One scale for the whole recording, so a quiet minute looks quiet beside a loud one.
        const all = await api.wave(source.sid, 0, source.duration, 2000);
        const peaks = Float32Array.from({ length: all.length / 2 }, (_, i) => Math.max(-all[2 * i], all[2 * i + 1])).sort();
        this.waveScale = { sid: source.sid, amp: Math.max(1e-5, peaks[Math.floor(peaks.length * 0.999)] * 1.4) };
      }
      const pad = (view.cur.t1 - view.cur.t0) * 0.5;
      const t0 = Math.max(0, view.cur.t0 - pad);
      const t1 = Math.min(source.duration, view.cur.t1 + pad);
      const data = await api.wave(source.sid, t0, t1, cols * 2);
      if (app().source?.sid === source.sid) this.waveData = { t0, t1, data };
    } catch {
      /* the next frame asks again */
    } finally {
      this.waveBusy = false;
      view.dirty = true;
    }
  }

  private drawWave() {
    if (!app().lay.wave || !app().source) return;
    const { c, w, h } = this.fit(this.el.wave);
    const d = this.waveData;
    const span = view.cur.t1 - view.cur.t0;
    const stale = !d || view.cur.t0 < d.t0 - 1e-6 || view.cur.t1 > d.t1 + 1e-6 || (d.t1 - d.t0) / span > 3.5;
    if (stale || this.waveScale.sid !== app().source!.sid) void this.loadWave(w);
    if (d) {
      const n = d.data.length / 2;
      const mid = h / 2;
      const k = h / 2 / this.waveScale.amp;
      c.fillStyle = "rgba(140,170,210,.8)";
      for (let x = 0; x < w; x++) {
        const i0 = Math.floor(((this.t(x) - d.t0) / (d.t1 - d.t0)) * n);
        const i1 = Math.max(i0 + 1, Math.floor(((this.t(x + 1) - d.t0) / (d.t1 - d.t0)) * n));
        if (i1 <= 0 || i0 >= n) continue;
        let mn = 1e9;
        let mx = -1e9;
        for (let i = Math.max(0, i0); i < Math.min(n, i1); i++) {
          mn = Math.min(mn, d.data[2 * i]);
          mx = Math.max(mx, d.data[2 * i + 1]);
        }
        const y0 = clamp(mid - mx * k, 0, h);
        const y1 = clamp(mid - mn * k, 0, h);
        c.fillRect(x, y0, 1, Math.max(1, y1 - y0));
      }
    }
    this.playhead(c, h);
  }

  // ---------- score lane ----------
  private drawScore() {
    const { c, w, h } = this.fit(this.el.score);
    const s = app();
    if (!s.source) return;
    const run = s.runs.find((r) => r.model === s.primary);
    const tau = s.primary ? tauOf(s, s.primary) : 0.5;
    const Y = (v: number) => 4 + (1 - v) * (h - 8);
    const ty = Y(tau);
    c.font = MONO;
    c.textBaseline = "middle";
    if (run?.trace?.values.length) {
      const { dt, values } = run.trace;
      const trace = () => {
        c.beginPath();
        for (let x = 0; x <= w; x++) {
          const i0 = clamp(Math.floor(this.t(x) / dt), 0, values.length - 1);
          const i1 = clamp(Math.ceil(this.t(x + 1) / dt), i0 + 1, values.length);
          let m = 0;
          for (let i = i0; i < i1; i++) m = Math.max(m, values[i]);
          if (this.t(x) > values.length * dt) break;
          c.lineTo(x, Y(m));
        }
      };
      c.save();
      c.beginPath(); c.rect(0, 0, w, ty); c.clip();
      trace();
      c.lineTo(w, h); c.lineTo(0, h); c.closePath();
      c.fillStyle = "rgba(251,191,36,.22)";
      c.fill();
      c.restore();
      trace();
      c.strokeStyle = C.amber;
      c.lineWidth = 1.5;
      c.lineJoin = "round";
      c.stroke();
    } else {
      // A model with no frame scores: show its detections' scores as stems instead.
      for (const b of boxesOf(s)) {
        if (b.src !== "model") continue;
        c.fillStyle = colorOf(b);
        c.globalAlpha = b.below ? 0.35 : 1;
        c.fillRect(this.x(b.t0), Y(b.score), Math.max(2, this.x(b.t1) - this.x(b.t0)), h - Y(b.score));
      }
      c.globalAlpha = 1;
    }
    c.setLineDash([4, 4]);
    c.strokeStyle = C.muted;
    c.lineWidth = 1;
    c.beginPath(); c.moveTo(0, ty); c.lineTo(w, ty); c.stroke();
    c.setLineDash([]);
    const text = `τ ${tau.toFixed(2)}`;
    const tw = c.measureText(text).width + 12;
    const cy = clamp(ty - 9, 2, h - 20);
    c.fillStyle = C.amber;
    c.beginPath(); c.roundRect(w - tw - 6, cy, tw, 18, 5); c.fill();
    c.fillStyle = C.ink;
    c.fillText(text, w - tw, cy + 9.5);
    c.fillStyle = C.dim;
    c.fillText(run ? `${s.models.find((m) => m.id === s.primary)?.name ?? s.primary} score` : "No model run yet", 8, 11);
    this.playhead(c, h);
  }

  private drawRuler() {
    const { c, w } = this.fit(this.el.ruler);
    if (!app().source) return;
    const span = view.cur.t1 - view.cur.t0;
    const step = tickStep(span, 11, TIME_STEPS);
    c.font = MONO;
    c.textBaseline = "middle";
    for (let t = Math.ceil(view.cur.t0 / step) * step; t <= view.cur.t1 + 1e-6; t += step) {
      const x = this.x(t);
      c.fillStyle = C.line;
      c.fillRect(Math.round(x), 0, 1, 6);
      const text = fmtTime(t + 1e-9, step < 1 ? 1 : 0);
      c.fillStyle = C.muted;
      if (x > 16 && x < w - 34) c.fillText(text, x - c.measureText(text).width / 2, 15);
    }
  }

  // ---------- DOM readouts ----------
  private placeBar() {
    const bar = this.el.bar;
    const sel = selected(app());
    if (!sel || this.drag || app().gallery || this.x(sel.t1) < 0 || this.x(sel.t0) > this.W) {
      bar.hidden = true;
      return;
    }
    const yb = this.y(sel.f0) + 12;
    bar.hidden = false;
    bar.style.left = `${clamp((this.x(sel.t0) + this.x(sel.t1)) / 2, 130, Math.max(130, this.W - 190))}px`;
    bar.style.top = `${yb + 36 > this.H - 40 ? Math.max(6, this.y(sel.f1) - 66) : yb}px`;
  }

  private readouts() {
    const { meta } = app();
    const span = view.cur.t1 - view.cur.t0;
    const res = meta ? ` · ${meta.bin_hz < 10 ? meta.bin_hz.toFixed(1) : Math.round(meta.bin_hz)} Hz × ${Math.round(meta.hop_s * 2 ** this.level * 1000)} ms` : "";
    const band = `${Math.round(view.cur.f0)}–${Math.round(view.cur.f1)} Hz`;
    this.el.zoom.textContent = `${span < 120 ? `${span.toFixed(1)} s` : fmtTime(span, 0)} · ${band}${res}`;
    if (this.el.clock) this.el.clock.textContent = fmtTime(playTime() ?? view.cursor);
    if (this.mouse && !this.drag) {
      const t = this.t(this.mouse.x);
      const f = this.f(this.mouse.y);
      const db = this.dbAt(t, f);
      this.el.hud.textContent = `${fmtTime(t)}   ${Math.round(f)} Hz   ${db === null || db < -190 ? "–" : db.toFixed(0)} dB`;
    }
  }

  // ---------- input ----------
  private pos(e: MouseEvent) {
    const r = this.el.wrap.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  }

  private hit(p: { x: number; y: number }): Box | null {
    let best: Box | null = null;
    const size = (b: Box) => b.t1 - b.t0 + (b.src === "ref" ? 9 : 0);
    for (const b of boxesOf(app())) {
      if (b.t1 < view.cur.t0 || b.t0 > view.cur.t1) continue;
      if (p.x >= this.x(b.t0) - 4 && p.x <= this.x(b.t1) + 4 && p.y >= this.y(b.f1) - 4 && p.y <= this.y(b.f0) + 4)
        if (!best || size(b) < size(best)) best = b;
    }
    return best;
  }

  private hitEdge(p: { x: number; y: number }) {
    const b = selected(app());
    if (!b || b.src === "ref") return null;
    const x0 = this.x(b.t0);
    const x1 = this.x(b.t1);
    const yt = this.y(b.f1);
    const yb = this.y(b.f0);
    const inY = p.y > yt - 6 && p.y < yb + 6;
    const inX = p.x > x0 - 6 && p.x < x1 + 6;
    if (inY && Math.abs(p.x - x0) < 6) return "t0" as const;
    if (inY && Math.abs(p.x - x1) < 6) return "t1" as const;
    if (inX && Math.abs(p.y - yt) < 6) return "f1" as const;
    if (inX && Math.abs(p.y - yb) < 6) return "f0" as const;
    return null;
  }

  private on<K extends keyof HTMLElementEventMap>(
    el: HTMLElement,
    type: K,
    fn: (e: HTMLElementEventMap[K]) => void,
    opts?: AddEventListenerOptions,
  ) {
    el.addEventListener(type, fn, opts);
    this.cleanup.push(() => el.removeEventListener(type, fn, opts));
  }

  /** Drag on a lane: `fn(x, y, rect, first)`. */
  private dragOn(cv: HTMLCanvasElement, fn: (x: number, y: number, r: DOMRect, first: boolean) => void) {
    const el = cv.parentElement!;
    this.on(el, "pointerdown", (e) => {
      if (!app().source) return;
      el.setPointerCapture(e.pointerId);
      const r = el.getBoundingClientRect();
      fn(e.clientX - r.left, e.clientY - r.top, r, true);
      const move = (ev: PointerEvent) => fn(ev.clientX - r.left, ev.clientY - r.top, r, false);
      const up = () => {
        el.removeEventListener("pointermove", move);
        el.removeEventListener("pointerup", up);
      };
      el.addEventListener("pointermove", move);
      el.addEventListener("pointerup", up);
    });
  }

  private bind() {
    const wrap = this.el.wrap;
    const inChrome = (e: Event) => !!(e.target as HTMLElement).closest(".float.live, .tbar, .gallery");

    this.on(wrap, "pointerdown", (e) => {
      if (inChrome(e) || !app().source) return;
      const p = this.pos(e);
      wrap.setPointerCapture(e.pointerId);
      if (e.button === 1 || e.altKey) {
        this.drag = { k: "pan", x: p.x, t0: view.target.t0, t1: view.target.t1 };
        return;
      }
      if (p.x < AXIS_W) {
        this.drag = { k: "fpan", y: p.y, f0: view.target.f0, f1: view.target.f1 };
        return;
      }
      const edge = this.hitEdge(p);
      const sel = selected(app());
      if (edge && sel) {
        this.drag = { k: "edge", edge, box: sel, geom: { t0: sel.t0, t1: sel.t1, f0: sel.f0, f1: sel.f1 } };
        return;
      }
      const b = this.hit(p);
      if (b) {
        select(b.id);
        if (this.x(b.t0) < this.W * 0.06 || this.x(b.t1) > this.W * 0.86) {
          const span = view.target.t1 - view.target.t0;
          const mid = (b.t0 + b.t1) / 2;
          view.setTime(mid - span / 2, mid + span / 2);
        }
        return;
      }
      const t = this.t(p.x);
      const f = this.f(p.y);
      this.drag = { k: "draw", t, f, t2: t, f2: f, x: p.x, y: p.y, moved: false };
    });

    this.on(wrap, "pointermove", (e) => {
      const p = this.pos(e);
      this.mouse = p;
      view.dirty = true;
      const d = this.drag;
      if (d?.k === "pan") {
        const dt = ((p.x - d.x) / this.W) * (d.t1 - d.t0);
        view.setTime(d.t0 - dt, d.t1 - dt, true);
      } else if (d?.k === "fpan") {
        // The frequency under the pointer stays under it.
        const df = ((p.y - d.y) / this.H) * (d.f1 - d.f0);
        view.setFreq(d.f0 + df, d.f1 + df, true);
      } else if (d?.k === "edge") {
        const g = d.geom;
        if (d.edge === "t0") g.t0 = clamp(this.t(p.x), 0, g.t1 - 0.05);
        if (d.edge === "t1") g.t1 = clamp(this.t(p.x), g.t0 + 0.05, view.duration);
        if (d.edge === "f0") g.f0 = clamp(this.f(p.y), 0, g.f1 - 5);
        if (d.edge === "f1") g.f1 = clamp(this.f(p.y), g.f0 + 5, view.nyquist);
      } else if (d?.k === "draw") {
        d.t2 = clamp(this.t(p.x), 0, view.duration);
        d.f2 = clamp(this.f(p.y), 0, view.nyquist);
        if (Math.hypot(p.x - d.x, p.y - d.y) > 5) d.moved = true;
      } else {
        const edge = this.hitEdge(p);
        const h = edge ? selected(app()) : this.hit(p);
        this.hover = h?.id ?? null;
        wrap.style.cursor =
          p.x < AXIS_W ? "ns-resize" : edge ? (edge[0] === "t" ? "ew-resize" : "ns-resize") : h ? "pointer" : "crosshair";
      }
    });

    this.on(wrap, "pointerup", () => {
      const d = this.drag;
      this.drag = null;
      view.dirty = true;
      if (d?.k === "edge") editBox(d.box, d.geom);
      if (d?.k !== "draw") return;
      if (d.moved && Math.abs(d.t2 - d.t) > 0.05 && Math.abs(d.f2 - d.f) > 4) {
        const m = addMark({
          t0: Math.min(d.t, d.t2), t1: Math.max(d.t, d.t2), f0: Math.min(d.f, d.f2), f1: Math.max(d.f, d.f2),
        });
        this.flash(m.id);
      } else {
        view.cursor = d.t;
        if (app().sel) select(null);
        if (playTime() !== null) void play(view.cursor);
      }
    });

    this.on(wrap, "pointerleave", () => {
      this.mouse = null;
      this.hover = null;
      view.dirty = true;
    });

    this.on(wrap, "dblclick", (e) => {
      if (inChrome(e) || !app().source) return;
      const p = this.pos(e);
      if (p.x < AXIS_W) return view.fitFreq();
      const b = this.hit(p);
      if (b) view.flyTo(b);
      else {
        // Look for the call within ~10 px of the click, whatever the zoom.
        const rt = Math.max(0.12, (10 / this.W) * (view.cur.t1 - view.cur.t0));
        const rf = Math.max(14, (10 / this.H) * (view.cur.f1 - view.cur.f0));
        void growAt(this.t(p.x), this.f(p.y), rt, rf);
      }
    });

    this.on(
      wrap,
      "wheel",
      (e) => {
        if ((e.target as HTMLElement).closest(".gallery") || !app().source) return;
        e.preventDefault();
        const p = this.pos(e);
        const span = view.target.t1 - view.target.t0;
        if (e.shiftKey || p.x < AXIS_W) {
          const fc = view.target.f0 + ((this.H - p.y) / this.H) * (view.target.f1 - view.target.f0);
          view.zoomFreqAt(fc, Math.exp((e.deltaY || e.deltaX) * 0.0025));
        } else if (e.ctrlKey || Math.abs(e.deltaY) >= Math.abs(e.deltaX)) {
          view.zoomAt(view.target.t0 + (p.x / this.W) * span, Math.exp(e.deltaY * (e.ctrlKey ? 0.012 : 0.0024)));
        } else view.panBy((e.deltaX / this.W) * span, true);
      },
      { passive: false },
    );

    this.dragOn(this.el.ov, (x, _y, r) => {
      const span = view.target.t1 - view.target.t0;
      const mid = (x / r.width) * view.duration;
      view.setTime(mid - span / 2, mid + span / 2);
    });
    this.dragOn(this.el.score, (_x, y, r) => {
      const { primary } = app();
      if (primary) setTau(primary, clamp(Math.round((1 - (y - 4) / (r.height - 8)) * 100) / 100, 0.01, 0.99));
    });
    let grab = { x: 0, t0: 0, t1: 0 };
    const pan = (x: number, _y: number, r: DOMRect, first: boolean) => {
      if (first) grab = { x, t0: view.target.t0, t1: view.target.t1 };
      else {
        const dt = ((x - grab.x) / r.width) * (grab.t1 - grab.t0);
        view.setTime(grab.t0 - dt, grab.t1 - dt, true);
      }
    };
    this.dragOn(this.el.ruler, pan);
    this.dragOn(this.el.wave, pan);
  }
}

/** Space: stop, or play the selection, or play from the cursor. */
export function togglePlay() {
  const s = app();
  if (playTime() !== null) {
    const t = stop();
    if (t !== null) view.cursor = clamp(t, 0, view.duration);
    view.dirty = true;
    return;
  }
  const b = selected(s);
  if (b) void play(b.t0 - 0.25, b.t1 + 0.25, s.solo ? b : undefined);
  else void play(view.cursor);
}

