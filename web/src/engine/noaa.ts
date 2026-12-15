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
 *  chunk deletes them. A browser that cannot write there holds them in memory instead. */
const canKeep = typeof FileSystemFileHandle !== "undefined" && "createWritable" in FileSystemFileHandle.prototype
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

/** The recording, if it is on disk whole. */
export async function kept(f: ArchiveFile) {
  if (!canKeep) return null;
  try {
    const file = await (await (await keptDir()).getFileHandle(keptName(f))).getFile();
    return file.size === f.size ? file : null;
  } catch {
    return null;
  }
}

/** Deletes the recording from disk. */
export async function forget(f: ArchiveFile) {
  if (canKeep) await (await keptDir()).removeEntry(keptName(f)).catch(() => {});
}

/** Deletes every recording on disk but these (by keptName). */
export async function keepOnly(names: Set<string>) {
  if (!canKeep) return;
  const dir = await keptDir();
  for await (const name of dir.keys()) if (!names.has(name)) await dir.removeEntry(name).catch(() => {});
}
