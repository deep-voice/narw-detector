// Tile loading and caching. A tile is keyed by (audio, STFT settings, level, index) and by
// nothing else: zooming, panning and every display knob reuse what is already here.
import { api } from "../engine/api";
import { specKey, type SpecParams, type TileRef } from "../lib/geometry";

export interface Tile extends TileRef {
  data: Uint16Array; // float16 dB, [bins x 512], row 0 = lowest frequency
  bins: number;
  tex: WebGLTexture | null;
  used: number;
}

const MAX_BYTES = 384 * 1024 * 1024;
const MAX_INFLIGHT = 6;
const id = (t: TileRef) => `${t.level}/${t.index}`;

export class TileStore {
  private tiles = new Map<string, Tile>();
  private inflight = new Map<string, AbortController>();
  private queue: TileRef[] = [];
  private bytes = 0;
  private scope = "";
  private clock = 0;
  /** Called when a tile arrives (redraw) and when one is dropped (free its texture). */
  onLoad: (tile: Tile) => void = () => {};
  onEvict: (t: Tile) => void = () => {};

  constructor(
    private sid: string,
    private spec: SpecParams,
    private bins: number,
  ) {
    this.scope = `${sid}|${specKey(spec)}`;
  }

  matches(sid: string, spec: SpecParams) {
    return this.scope === `${sid}|${specKey(spec)}`;
  }

  get(t: TileRef) {
    const tile = this.tiles.get(id(t));
    if (tile) tile.used = ++this.clock;
    return tile;
  }

  /** The nearest loaded ancestor, so there is always something to draw. */
  ancestor(t: TileRef, topLevel: number) {
    for (let cur = { level: t.level + 1, index: t.index >> 1 }; cur.level <= topLevel; ) {
      const tile = this.get(cur);
      if (tile) return tile;
      cur = { level: cur.level + 1, index: cur.index >> 1 };
    }
    return undefined;
  }

  /** Declare what the current frame needs, most urgent first. Queued work nobody wants is dropped. */
  want(list: TileRef[]) {
    this.queue = list.filter((t) => !this.tiles.has(id(t)) && !this.inflight.has(id(t)));
    this.pump();
  }

  private pump() {
    while (this.inflight.size < MAX_INFLIGHT && this.queue.length) {
      const t = this.queue.shift()!;
      const key = id(t);
      const ctl = new AbortController();
      this.inflight.set(key, ctl);
      api
        .tile(this.sid, this.spec, t.level, t.index, !!t.background, ctl.signal)
        .then((data) => {
          const tile = { ...t, data, bins: this.bins, tex: null, used: ++this.clock };
          this.tiles.set(key, tile);
          this.bytes += data.byteLength;
          this.evict();
          this.onLoad(tile);
        })
        .catch(() => {})
        .finally(() => {
          this.inflight.delete(key);
          this.pump();
        });
    }
  }

  private evict() {
    if (this.bytes <= MAX_BYTES) return;
    const byAge = [...this.tiles.entries()].sort((a, b) => a[1].used - b[1].used);
    for (const [key, tile] of byAge) {
      if (this.bytes <= MAX_BYTES * 0.8) break;
      this.tiles.delete(key);
      this.bytes -= tile.data.byteLength;
      this.onEvict(tile);
    }
  }

  dispose() {
    for (const ctl of this.inflight.values()) ctl.abort();
    for (const tile of this.tiles.values()) this.onEvict(tile);
    this.tiles.clear();
    this.queue = [];
  }
}
