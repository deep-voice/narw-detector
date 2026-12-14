// Turning dB into pixels on the CPU: half-float decoding, colour tables, and the self-exposed
// thumbnails. The main spectrogram does the same mapping on the GPU (stage/gl.ts).

/** Lookup table: IEEE half-float bit pattern -> number. Built once (256 KB). */
export const HALF = (() => {
  const t = new Float32Array(65536);
  for (let i = 0; i < 65536; i++) {
    const sign = i & 0x8000 ? -1 : 1;
    const exp = (i >> 10) & 0x1f;
    const frac = i & 0x3ff;
    t[i] =
      exp === 0
        ? sign * 2 ** -14 * (frac / 1024)
        : exp === 31
          ? frac
            ? NaN
            : sign * Infinity
          : sign * 2 ** (exp - 15) * (1 + frac / 1024);
  }
  return t;
})();

export const COLORMAPS: Record<string, string[]> = {
  magma: [
    "#000004", "#140E36", "#3B0F70", "#641A80", "#8C2981", "#B73779",
    "#DE4968", "#F7705C", "#FE9F6D", "#FECF92", "#FCFDBF",
  ],
  viridis: [
    "#440154", "#482878", "#3E4A89", "#31688E", "#26828E",
    "#1F9E89", "#35B779", "#6DCD59", "#B4DE2C", "#FDE725",
  ],
  abyss: ["#02050B", "#081A33", "#0C3B5F", "#11698A", "#1FA0A8", "#5FD3BC", "#C9F5DC", "#FFFFFF"],
  gray: ["#000000", "#FFFFFF"],
};

/** 256 RGBA entries for a named colormap. */
export function buildLut(name: string): Uint8Array {
  const stops = (COLORMAPS[name] ?? COLORMAPS.magma).map((h) =>
    [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)),
  );
  const lut = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const x = (i / 255) * (stops.length - 1);
    const k = Math.min(stops.length - 2, Math.floor(x));
    const u = x - k;
    for (let c = 0; c < 3; c++) lut[i * 4 + c] = Math.round(stops[k][c] + (stops[k + 1][c] - stops[k][c]) * u);
    lut[i * 4 + 3] = 255;
  }
  return lut;
}

function percentile(sorted: Float32Array, p: number) {
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(p * (sorted.length - 1))))];
}

/**
 * Paint a float16 dB patch (row 0 = lowest frequency) into a canvas, low frequency at the bottom.
 * `range` fixes the exposure; without it the patch is exposed on its own percentiles, which is
 * right for judging one call by eye and wrong for comparing two patches.
 */
export function paintPatch(
  canvas: HTMLCanvasElement,
  data: Uint16Array,
  w: number,
  h: number,
  lut: Uint8Array,
  range?: { lo: number; hi: number },
) {
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(w, h);
  const db = new Float32Array(w * h);
  for (let i = 0; i < db.length; i++) db[i] = HALF[data[i]];
  let lo = range?.lo ?? 0;
  let hi = range?.hi ?? 1;
  if (!range) {
    const sorted = Float32Array.from(db).sort();
    lo = percentile(sorted, 0.3);
    hi = Math.max(lo + 12, percentile(sorted, 0.998));
  }
  const scale = 255 / (hi - lo);
  for (let y = 0; y < h; y++) {
    const src = (h - 1 - y) * w;
    for (let x = 0; x < w; x++) {
      const u = Math.min(255, Math.max(0, ((db[src + x] - lo) * scale) | 0)) * 4;
      const o = (y * w + x) * 4;
      img.data[o] = lut[u];
      img.data[o + 1] = lut[u + 1];
      img.data[o + 2] = lut[u + 2];
      img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}
