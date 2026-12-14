// Small spectrogram pictures of one call. Each is exposed on its own percentiles: here the reader
// judges one call at a time, so a faint call in a quiet minute and a faint call under a ship both
// have to be readable. (The main view does the opposite: one exposure for the whole recording.)
import { useEffect, useRef } from "react";
import { api, type BoxGeom } from "../engine/api";
import { specKey } from "../lib/geometry";
import { buildLut, paintPatch } from "../lib/pixels";
import { useApp, type Box } from "../store";

const patches = new Map<string, Promise<Uint16Array>>();
const luts = new Map<string, Uint8Array>();
export const lutFor = (name: string) => luts.get(name) ?? luts.set(name, buildLut(name)).get(name)!;

/** The rectangle a thumbnail shows: the box plus context on every side. */
export function cropRegion(b: BoxGeom, duration: number, nyquist: number, pad = 0.55): BoxGeom {
  return {
    t0: Math.max(0, b.t0 - pad),
    t1: Math.min(duration, b.t1 + pad),
    f0: Math.max(0, b.f0 - 60),
    f1: Math.min(nyquist, b.f1 + 100),
  };
}

export function usePatch(region: BoxGeom | null, w: number, h: number) {
  const source = useApp((s) => s.source);
  const spec = useApp((s) => s.spec);
  const flat = useApp((s) => s.disp.flat);
  if (!source || !region) return null;
  const key = [source.sid, specKey(spec), region.t0.toFixed(3), region.t1.toFixed(3), region.f0 | 0, region.f1 | 0, w, h, flat].join("|");
  let p = patches.get(key);
  if (!p) {
    p = api.crop(source.sid, spec, region, w, h, flat);
    patches.set(key, p);
    p.catch(() => patches.delete(key));
    if (patches.size > 1500) patches.delete(patches.keys().next().value!);
  }
  return { key, promise: p };
}

export function Thumb({ box, w, h }: { box: Box; w: number; h: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const source = useApp((s) => s.source);
  const cmap = useApp((s) => s.disp.cmap);
  const region = source ? cropRegion(box, source.duration, source.sr / 2) : null;
  const patch = usePatch(region, w * 2, h * 2);
  useEffect(() => {
    let live = true;
    patch?.promise
      .then((data) => live && ref.current && paintPatch(ref.current, data, w * 2, h * 2, lutFor(cmap)))
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [patch?.key, cmap, w, h]);
  return <canvas ref={ref} width={w * 2} height={h * 2} />;
}
