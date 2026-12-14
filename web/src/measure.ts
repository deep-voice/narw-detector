// Measurements of what is inside a box (peak, sweep, level above noise, contour). Computed by the
// engine on base-resolution data, cached here by box geometry and STFT settings.
import { create } from "zustand";
import { api, type BoxGeom, type Measure } from "./engine/api";
import { specKey } from "./lib/geometry";
import { app } from "./store";
import { view } from "./stage/view";

const useMeasures = create<{ byKey: Record<string, Measure | null> }>(() => ({ byKey: {} }));
const pending = new Set<string>();

function keyOf(g: BoxGeom) {
  const { source, spec } = app();
  return `${source?.sid}|${specKey(spec)}|${g.t0.toFixed(3)}|${g.t1.toFixed(3)}|${g.f0.toFixed(1)}|${g.f1.toFixed(1)}`;
}

function request(g: BoxGeom, key: string) {
  const { source, spec } = app();
  if (!source || pending.has(key)) return;
  pending.add(key);
  api
    .measure(source.sid, spec, { t0: g.t0, t1: g.t1, f0: g.f0, f1: g.f1 })
    .catch(() => null)
    .then((m) => {
      pending.delete(key);
      useMeasures.setState((s) => ({ byKey: { ...s.byKey, [key]: m } }));
      view.dirty = true;
    });
}

/** For the draw loop: the measurement if it is already here, and ask for it if not. */
export function measureNow(g: BoxGeom): Measure | null {
  const key = keyOf(g);
  const m = useMeasures.getState().byKey[key];
  if (m === undefined) request(g, key);
  return m ?? null;
}

/** For panels: re-renders when the measurement arrives. */
export function useMeasure(g: BoxGeom | null): Measure | null {
  const key = g ? keyOf(g) : "";
  const m = useMeasures((s) => s.byKey[key]);
  if (g && m === undefined) request(g, key);
  return m ?? null;
}
