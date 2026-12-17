// NOAA's passive acoustic archive (NCEI), read from its public Google Cloud bucket. Google's JSON
// API lets any web page read the bucket (CORS); the bucket's own address does not, so every
// request goes through the JSON API.
import { RECORDING } from "../lib/formats";

const BUCKET = "noaa-passive-bioacoustic";
const API = `https://storage.googleapis.com/storage/v1/b/${BUCKET}/o`;
export const ARCHIVE_URL = `gs://${BUCKET}/`;

export interface ArchiveFile {
  /** The object's full name, "nefsc/audio/.../6081_20220207_182000.flac". */
  name: string;
  size: number;
  /** When it was written, an ISO date: the downloaded File's lastModified. */
  updated: string;
}

/** A folder from what is typed: "gs://noaa-passive-bioacoustic/nefsc/audio", a Google Cloud
 *  console link or a path, to "nefsc/audio/"; a recording's path to its folder. */
export function folderOf(typed: string) {
  let p = typed.trim().replace(/^(gs:\/\/|https:\/\/[^/]+\/(storage\/browser\/)?)noaa-passive-bioacoustic\/?/, "");
  p = p.replace(/[?#].*$/, "").replace(/^\/+/, "");
  if (RECORDING.test(p)) p = p.slice(0, p.lastIndexOf("/") + 1);
  return p && !p.endsWith("/") ? `${p}/` : p;
}

export interface Listing {
  folders: string[];
  files: ArchiveFile[];
  /** The token for the next page, when the folder has more than one. */
  next?: string;
}

interface ApiListing {
  prefixes?: string[];
  items?: { name: string; size: string; updated: string }[];
  nextPageToken?: string;
}

/** How much of the archive one chunk holds. A whole folder is hundreds of gigabytes: it goes
 *  through in chunks, and the browser keeps two chunks' audio at most (recordings.ts). */
export const CHUNK_BYTES = 2e9;

/** Consecutive files grouped into chunks of at most `limit` bytes, a larger file making one of
 *  its own: each file's chunk, from 0. */
export function chunksOf(sizes: number[], limit: number) {
  let chunk = 0;
  let used = 0;
  return sizes.map((size) => {
    if (used > 0 && used + size > limit) {
      chunk++;
      used = 0;
    }
    used += size;
    return chunk;
  });
}

/** One page of a folder ("nefsc/audio/", or "" for the top): its folders and files. */
export async function list(prefix: string, pageToken?: string): Promise<Listing> {
  const query = new URLSearchParams({
    prefix, delimiter: "/", maxResults: "1000", fields: "prefixes,items(name,size,updated),nextPageToken",
  });
  if (pageToken) query.set("pageToken", pageToken);
  const res = await fetch(`${API}?${query}`);
  if (!res.ok) throw new Error(`NOAA's archive answered ${res.status}.`);
  const d: ApiListing = await res.json();
  return {
    folders: d.prefixes ?? [],
    files: (d.items ?? []).map((i) => ({ name: i.name, size: Number(i.size), updated: i.updated })),
    next: d.nextPageToken,
  };
}

/** The recording's bytes from the archive, counted: progress (0 to 1) every half percent. */
async function fetchCounted(f: ArchiveFile, onProgress: (p: number) => void, signal?: AbortSignal) {
  const res = await fetch(`${API}/${encodeURIComponent(f.name)}?alt=media`, { signal });
  if (!res.ok || !res.body) throw new Error(`NOAA's archive answered ${res.status}.`);
  let got = 0;
  let step = 0;
  return res.body.pipeThrough(new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, out) {
      got += chunk.byteLength;
      const now = Math.floor((got / f.size) * 200);
      if (now > step) onProgress((step = now) / 200);
      out.enqueue(chunk);
    },
  }));
}

const short = (got: number, f: ArchiveFile) => new Error(`The download stopped at ${got} of ${f.size} bytes.`);

/** Downloads the file, reporting progress (0 to 1) every half percent. */
export async function download(f: ArchiveFile, onProgress: (p: number) => void, signal?: AbortSignal) {
  // Through a Response, the bytes go to the browser's own storage, not this page's memory.
  const blob = await new Response(await fetchCounted(f, onProgress, signal)).blob();
  if (blob.size !== f.size) throw short(blob.size, f);
  return new File([blob], f.name.slice(f.name.lastIndexOf("/") + 1), { lastModified: Date.parse(f.updated) });
}

// ---------------------------------------------------------------- kept on disk

/** The chunks being worked on are kept on disk, in the browser's storage for this page (the
 *  origin private file system), so a reload does not download them again; moving on to the next
 *  chunk deletes them. A browser that cannot write there holds them in memory instead. The 2 kHz
 *  copies of recordings from the computer are kept there too (recordings.keepLocalCopy). */
export const canKeep = typeof FileSystemFileHandle !== "undefined" && "createWritable" in FileSystemFileHandle.prototype
  && typeof navigator.storage?.getDirectory === "function";

const keptDir = async () => (await navigator.storage.getDirectory()).getDirectoryHandle("archive", { create: true });

/** A recording's name on disk: its path and date, so a changed recording is not taken for it. */
export const keptName = (f: ArchiveFile) => encodeURIComponent(`${f.name}|${f.updated}`);

/** Downloads the recording to disk (or memory), reporting progress as download does. */
export async function keep(f: ArchiveFile, onProgress: (p: number) => void, signal?: AbortSignal) {
  if (!canKeep) return download(f, onProgress, signal);
  const dir = await keptDir();
  const handle = await dir.getFileHandle(keptName(f), { create: true });
  try {
    await (await fetchCounted(f, onProgress, signal)).pipeTo(await handle.createWritable());
    const file = await handle.getFile();
    if (file.size !== f.size) throw short(file.size, f);
    return file;
  } catch (e) {
    await dir.removeEntry(keptName(f)).catch(() => {});
    throw e;
  }
}

/** A 2 kHz copy's file on disk: the name of the recording it copies (keptName, or
 *  recordings.copyName for one from the computer) and ".2k". */
const copyFile = (name: string) => `${name}.2k`;

/** The 2 kHz copy on disk of the recording by this name, or null. */
export async function keptCopy(name: string) {
  if (!canKeep) return null;
  try {
    return await (await (await keptDir()).getFileHandle(copyFile(name))).getFile();
  } catch {
    return null;
  }
}

/** Writes a recording at 2 kHz (x, from its scan or the viewer) to disk as its copy (wav2k). */
export async function keepCopy(name: string, x: Float32Array<ArrayBuffer>) {
  const handle = await (await keptDir()).getFileHandle(copyFile(name), { create: true });
  const out = await handle.createWritable();
  await out.write(wav2k(x));
  await out.close();
  return handle.getFile();
}

/** Deletes the 2 kHz copy of the recording by this name. */
export async function forgetCopy(name: string) {
  if (!canKeep) return;
  await (await keptDir()).removeEntry(copyFile(name)).catch(() => {});
}

/** The bytes on disk of the 2 kHz copies whose names start with `prefix`. */
export async function copiesBytes(prefix: string) {
  if (!canKeep) return 0;
  let bytes = 0;
  for await (const handle of (await keptDir()).values()) {
    if (handle.kind === "file" && handle.name.startsWith(prefix) && handle.name.endsWith(".2k")) {
      bytes += (await (handle as FileSystemFileHandle).getFile()).size;
    }
  }
  return bytes;
}

/** The recording on disk: its 2 kHz copy if it was scanned, else the original if it is whole. */
export async function kept(f: ArchiveFile) {
  if (!canKeep) return null;
  const copy = await keptCopy(keptName(f));
  if (copy) return copy;
  try {
    const file = await (await (await keptDir()).getFileHandle(keptName(f))).getFile();
    return file.size === f.size ? file : null;
  } catch {
    return null;
  }
}

/** A mono WAV file of 32-bit floats at 2 kHz: the samples exactly as the detector and the viewer
 *  read them. */
export function wav2k(x: Float32Array<ArrayBuffer>) {
  const head = new DataView(new ArrayBuffer(44));
  const text = (at: number, s: string) => [...s].forEach((c, i) => head.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF");
  head.setUint32(4, 36 + 4 * x.length, true);
  text(8, "WAVEfmt ");
  head.setUint32(16, 16, true);
  head.setUint16(20, 3, true); // IEEE float
  head.setUint16(22, 1, true);
  head.setUint32(24, 2000, true);
  head.setUint32(28, 2000 * 4, true);
  head.setUint16(32, 4, true);
  head.setUint16(34, 32, true);
  text(36, "data");
  head.setUint32(40, 4 * x.length, true);
  return new Blob([head, x], { type: "audio/wav" });
}

/** After its scan, the recording is kept at 2 kHz in place of the original (x, from the scan):
 *  a fraction of the size, and read for the viewer without decoding or resampling. On disk, the
 *  original is deleted once the copy is whole. */
export async function keep2k(f: ArchiveFile, x: Float32Array<ArrayBuffer>) {
  if (!canKeep) return new File([wav2k(x)], `${f.name.slice(f.name.lastIndexOf("/") + 1)}.2k.wav`);
  const copy = await keepCopy(keptName(f), x);
  await (await keptDir()).removeEntry(keptName(f)).catch(() => {});
  return copy;
}

/** Deletes the recording from disk, the original and the copy. */
export async function forget(f: ArchiveFile) {
  if (!canKeep) return;
  const dir = await keptDir();
  for (const name of [keptName(f), copyFile(keptName(f))]) await dir.removeEntry(name).catch(() => {});
}

/** Deletes every recording on disk but these (by keptName, or recordings.copyName for a copy of
 *  one from the computer), with their copies. */
export async function keepOnly(names: Set<string>) {
  if (!canKeep) return;
  const dir = await keptDir();
  for await (const name of dir.keys()) {
    if (!names.has(name.replace(/\.2k$/, ""))) await dir.removeEntry(name).catch(() => {});
  }
}
