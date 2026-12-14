import { describe, expect, it } from "vitest";
import {
  fmtTime,
  levelFor,
  parentOf,
  parseFileTime,
  type SpecMeta,
  type SpecParams,
  tickStep,
  tilesAtLevel,
  tileSpan,
  TIME_STEPS,
  visibleTiles,
} from "./geometry";

const spec: SpecParams = { nfft: 512, hop: 64, window: "hann", pad: 1 };
const sr = 2000;
// one hour at 2 kHz
const frames = Math.floor((sr * 3600 - spec.nfft) / spec.hop) + 1;
const meta: SpecMeta = { bins: 257, frames, tile_w: 512, levels: 9, hop_s: 64 / sr, bin_hz: sr / 512 };

describe("tile geometry", () => {
  it("tiles at one level abut with no gap", () => {
    const a = tileSpan(meta, spec, sr, { level: 3, index: 4 });
    const b = tileSpan(meta, spec, sr, { level: 3, index: 5 });
    expect(a.start + a.dur).toBeCloseTo(b.start, 9);
  });

  it("a parent covers exactly its two children", () => {
    const kid = { level: 2, index: 6 };
    const sib = { level: 2, index: 7 };
    const par = tileSpan(meta, spec, sr, parentOf(kid));
    expect(parentOf(sib)).toEqual(parentOf(kid));
    expect(tileSpan(meta, spec, sr, kid).start).toBeCloseTo(par.start, 9);
    const s = tileSpan(meta, spec, sr, sib);
    expect(s.start + s.dur).toBeCloseTo(par.start + par.dur, 9);
  });

  it("picks the base level when zoomed in and the top level for the whole file", () => {
    expect(levelFor(meta, 0.001)).toBe(0);
    expect(levelFor(meta, meta.hop_s * 4)).toBe(2);
    expect(levelFor(meta, 3600 / 800)).toBe(7);
    expect(levelFor(meta, 1e9)).toBe(meta.levels - 1);
  });

  it("the top level is a single tile", () => {
    expect(tilesAtLevel(meta, meta.levels - 1)).toBe(1);
    expect(tilesAtLevel(meta, meta.levels - 2)).toBe(2);
  });

  it("visible tiles depend on the time range only, and stay inside the file", () => {
    const v = visibleTiles(meta, spec, sr, 0, 30, 60).map((t) => t.index);
    expect(v[0]).toBe(1);
    expect(v[v.length - 1]).toBe(3);
    expect(visibleTiles(meta, spec, sr, 0, -50, 1).map((t) => t.index)).toEqual([0]);
    const last = visibleTiles(meta, spec, sr, 0, 3590, 9999).pop()!;
    expect(last.index).toBe(tilesAtLevel(meta, 0) - 1);
  });
});

describe("formatting", () => {
  it("formats seconds as m:ss.cc and rolls into hours", () => {
    expect(fmtTime(73.5)).toBe("1:13.50");
    expect(fmtTime(3673, 0)).toBe("1:01:13");
  });
  it("keeps tick counts bounded", () => {
    expect(tickStep(28, 11, TIME_STEPS)).toBe(5);
    expect(tickStep(14400, 11, TIME_STEPS)).toBe(1800);
  });
});

describe("file-name timestamps", () => {
  it("reads four-digit and two-digit years", () => {
    expect(parseFileTime("EX01_20211208_210000.wav")?.toISOString()).toBe("2021-12-08T21:00:00.000Z");
    expect(parseFileTime("5444.20220203T101500.flac")?.toISOString()).toBe("2022-02-03T10:15:00.000Z");
    expect(parseFileTime("NEFSC_SB03_671383594.181119120014.wav")?.toISOString()).toBe(
      "2018-11-19T12:00:14.000Z",
    );
  });
  it("rejects names with no plausible stamp", () => {
    expect(parseFileTime("recording.wav")).toBeNull();
    expect(parseFileTime("take_999999999999.wav")).toBeNull();
  });
});
