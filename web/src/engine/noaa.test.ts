import { afterEach, describe, expect, it, vi } from "vitest";
import { chunksOf, download, folderOf, list, wav2k } from "./noaa";
import { openAudio } from "./pipeline.js";

afterEach(() => vi.unstubAllGlobals());

describe("folderOf", () => {
  it("reads gs:// links, console links and paths as a folder", () => {
    expect(folderOf("gs://noaa-passive-bioacoustic/nefsc/audio")).toBe("nefsc/audio/");
    expect(folderOf(" https://console.cloud.google.com/storage/browser/noaa-passive-bioacoustic/nefsc/audio/?pageState=x "))
      .toBe("nefsc/audio/");
    expect(folderOf("nefsc/audio/")).toBe("nefsc/audio/");
    expect(folderOf("gs://noaa-passive-bioacoustic/")).toBe("");
  });
  it("takes a recording's folder", () => {
    expect(folderOf("gs://noaa-passive-bioacoustic/nefsc/audio/x/6081_20220207_182000.flac")).toBe("nefsc/audio/x/");
  });
});

describe("chunksOf", () => {
  it("fills each chunk up to the limit, in order", () => {
    expect(chunksOf([1, 1, 1, 1, 1], 2)).toEqual([0, 0, 1, 1, 2]);
    expect(chunksOf([0.5, 1, 0.5, 1], 2)).toEqual([0, 0, 0, 1]);
  });
  it("gives a file larger than the limit a chunk of its own", () => {
    expect(chunksOf([1, 3, 1, 1], 2)).toEqual([0, 1, 2, 2]);
    expect(chunksOf([3], 2)).toEqual([0]);
  });
  it("puts 36 MB recordings 55 to a 2 GB chunk", () => {
    const of = chunksOf(new Array(4616).fill(36e6), 2e9);
    expect(of.filter((c) => c === 0)).toHaveLength(55);
    expect(of[of.length - 1]).toBe(Math.ceil(4616 / 55) - 1);
  });
});

/** What pipeline.js openAudio gives for a WAV file. */
interface Opened {
  sampleRate: number;
  frames: number;
  format: { type: string; encoding: string };
  read: (lo: number, hi: number) => Promise<Float64Array>;
}

describe("wav2k", () => {
  it("reads back as the same samples, at 2 kHz, mono", async () => {
    const x = Float32Array.from([0, 0.5, -0.25, 1e-7, -1, 0.123456789]);
    const audio = (await openAudio(wav2k(x))) as unknown as Opened;
    expect([audio.sampleRate, audio.frames, audio.format.type, audio.format.encoding]).toEqual([2000, 6, "WAV", "float"]);
    expect(Array.from(await audio.read(0, 6))).toEqual(Array.from(x));
  });
});

describe("list", () => {
  it("asks for one folder and returns its folders, files and next page", async () => {
    const fetch = vi.fn(async (_url: string) => new Response(JSON.stringify({
      prefixes: ["nefsc/audio/a/"], items: [{ name: "nefsc/audio/b.flac", size: "1234", updated: "2022-04-06T00:00:00Z" }],
      nextPageToken: "t",
    })));
    vi.stubGlobal("fetch", fetch);
    const l = await list("nefsc/audio/", "p");
    expect(l).toEqual({ folders: ["nefsc/audio/a/"], files: [{ name: "nefsc/audio/b.flac", size: 1234, updated: "2022-04-06T00:00:00Z" }], next: "t" });
    const url = new URL(fetch.mock.calls[0][0]);
    expect(url.pathname).toBe("/storage/v1/b/noaa-passive-bioacoustic/o");
    expect(Object.fromEntries(url.searchParams)).toMatchObject({ prefix: "nefsc/audio/", delimiter: "/", pageToken: "p" });
  });
});

describe("download", () => {
  const f = { name: "nefsc/audio/x/a.flac", size: 300_000, updated: "2022-04-06T00:00:00Z" };
  const body = (n: number) => new ReadableStream<Uint8Array>({
    start(c) {
      for (let i = 0; i < n; i += 50_000) c.enqueue(new Uint8Array(Math.min(50_000, n - i)).fill(7));
      c.close();
    },
  });

  it("gives the bytes as a File named and dated as in the archive, with progress", async () => {
    const fetch = vi.fn(async (_url: string) => new Response(body(f.size)));
    vi.stubGlobal("fetch", fetch);
    const progress: number[] = [];
    const file = await download(f, (p) => progress.push(p));
    expect([file.name, file.size, file.lastModified]).toEqual(["a.flac", f.size, Date.parse(f.updated)]);
    expect(new Uint8Array(await file.arrayBuffer()).every((b) => b === 7)).toBe(true);
    expect(progress.at(-1)).toBe(1);
    expect(progress).toEqual([...progress].sort((a, b) => a - b));
    expect(fetch.mock.calls[0][0]).toBe(
      "https://storage.googleapis.com/storage/v1/b/noaa-passive-bioacoustic/o/nefsc%2Faudio%2Fx%2Fa.flac?alt=media");
  });

  it("fails on a download that stops short", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(body(f.size - 1000))));
    await expect(download(f, () => {})).rejects.toThrow("stopped at 299000 of 300000 bytes");
  });
});
