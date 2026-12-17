import { afterEach, describe, expect, it, vi } from "vitest";
import { askToOpen, askToWrite, copyFileName, copyOf, isOurs, outDirs, wav16 } from "./copies";
import { wav2k } from "./noaa";
import { openAudio } from "./pipeline.js";

/** What pipeline.js openAudio gives for a WAV file. */
interface Opened {
  sampleRate: number;
  frames: number;
  format: { type: string; encoding: string; bits: number; channels: number };
  read: (lo: number, hi: number) => Promise<Float64Array>;
}

const KEY = "5420.210720120412.flac|174050400|1797520022719";

describe("wav16", () => {
  it("reads back at 2 kHz, mono, 16-bit, as the samples rounded to 1/32768", async () => {
    const x = Float32Array.from([0, 0.5, -0.25, 1e-7, 0.123456789, -0.999]);
    const wav = wav16(x, KEY);
    const audio = (await openAudio(wav)) as unknown as Opened;
    expect([audio.sampleRate, audio.frames]).toEqual([2000, 6]);
    expect(audio.format).toEqual({ type: "WAV", encoding: "int", bits: 16, channels: 1 });
    const back = Array.from(await audio.read(0, 6));
    expect(back).toEqual(Array.from(x, (v) => Math.round(v * 32768) / 32768));
    back.forEach((v, i) => expect(Math.abs(v - x[i])).toBeLessThanOrEqual(0.5 / 32768));
  });

  it("clips at full scale", async () => {
    const audio = (await openAudio(wav16(Float32Array.from([1, -1, 1.5, -1.5]), KEY))) as unknown as Opened;
    expect(Array.from(await audio.read(0, 4))).toEqual([32767 / 32768, -1, 32767 / 32768, -1]);
  });

  it("takes two bytes a sample", () => {
    const n = 2000 * 60;
    const head = wav16(new Float32Array(0), KEY).size;
    expect(wav16(new Float32Array(n), KEY).size).toBe(head + 2 * n);
  });
});

describe("copyOf", () => {
  it("gives the key a copy was made with, of any length", async () => {
    for (const key of [KEY, `${KEY}x`, "é.wav|1|2"]) expect(await copyOf(wav16(Float32Array.from([0.1]), key))).toBe(key);
  });

  it("gives null for a WAV that is not a copy", async () => {
    expect(await copyOf(wav2k(Float32Array.from([0.1, 0.2])))).toBeNull();
  });
});

describe("where a recording's copy and tables go", () => {
  it("mirrors the recording's subfolders under narw-detector/", () => {
    expect(outDirs("demo/5420.flac")).toEqual(["narw-detector"]);
    expect(outDirs("demo/2021/june/5420.flac")).toEqual(["narw-detector", "2021", "june"]);
    expect(copyFileName("demo/2021/5420.210720120412.flac")).toBe("5420.210720120412.2k.wav");
  });

  it("knows the app's own files", () => {
    expect(isOurs("demo/narw-detector/5420.2k.wav")).toBe(true);
    expect(isOurs("demo/narw-detector/2021/5420.2k.wav")).toBe(true);
    expect(isOurs("demo/5420.flac")).toBe(false);
    expect(isOurs("narw-detector.wav")).toBe(false);
  });
});

/** A folder handle that answers permission requests as given, and records what it was asked. */
function folder(answers: Partial<Record<"read" | "readwrite", PermissionState>>, now: PermissionState = "prompt") {
  const asked: string[] = [];
  const handle = {
    queryPermission: async () => now,
    requestPermission: async ({ mode }: { mode: "read" | "readwrite" }) => {
      asked.push(mode);
      return answers[mode] ?? "denied";
    },
  } as unknown as FileSystemDirectoryHandle;
  return { asked, handle };
}

describe("permission to write into a folder", () => {
  afterEach(() => vi.unstubAllGlobals());
  const clicks: (() => void)[] = [];
  const stubClicks = () => vi.stubGlobal("addEventListener", (type: string, fn: () => void) => type === "click" && clicks.push(fn));
  const click = async () => {
    clicks.splice(0).forEach((fn) => fn());
    await new Promise((r) => setTimeout(r, 0));
  };

  it("is asked for at the next click, once", async () => {
    stubClicks();
    const f = folder({ readwrite: "granted" });
    await askToWrite(f.handle);
    await askToWrite(f.handle);
    expect(f.asked).toEqual([]);
    await click();
    expect(f.asked).toEqual(["readwrite"]);
    await click();
    expect(f.asked).toEqual(["readwrite"]);
  });

  it("is not asked for a folder the page may already write into", async () => {
    stubClicks();
    const f = folder({}, "granted");
    await askToWrite(f.handle);
    await click();
    expect(f.asked).toEqual([]);
  });

  it("is not asked again once refused", async () => {
    stubClicks();
    const f = folder({ readwrite: "denied" });
    await askToWrite(f.handle);
    await click();
    await askToWrite(f.handle);
    await click();
    expect(f.asked).toEqual(["readwrite"]);
  });

  it("comes with reading a folder again; refused, reading alone is asked for, then only it", async () => {
    const both = folder({ readwrite: "granted" });
    expect(await askToOpen(both.handle)).toBe(true);
    expect(both.asked).toEqual(["readwrite"]);
    const readOnly = folder({ readwrite: "denied", read: "granted" });
    expect(await askToOpen(readOnly.handle)).toBe(true);
    expect(await askToOpen(readOnly.handle)).toBe(true);
    expect(readOnly.asked).toEqual(["readwrite", "read", "read"]);
    expect(await askToOpen(folder({}).handle)).toBe(false);
  });
});
