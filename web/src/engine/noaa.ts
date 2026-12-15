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

/** Downloads the file, reporting progress (0 to 1) every half percent. */
export async function download(f: ArchiveFile, onProgress: (p: number) => void, signal?: AbortSignal) {
  const res = await fetch(`${API}/${encodeURIComponent(f.name)}?alt=media`, { signal });
  if (!res.ok || !res.body) throw new Error(`NOAA's archive answered ${res.status}.`);
  let got = 0;
  let step = 0;
  const counted = res.body.pipeThrough(new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, out) {
      got += chunk.byteLength;
      const now = Math.floor((got / f.size) * 200);
      if (now > step) onProgress((step = now) / 200);
      out.enqueue(chunk);
    },
  }));
  // Through a Response, the bytes go to the browser's own storage, not this page's memory.
  const blob = await new Response(counted).blob();
  if (blob.size !== f.size) throw new Error(`The download stopped at ${blob.size} of ${f.size} bytes.`);
  return new File([blob], f.name.slice(f.name.lastIndexOf("/") + 1), { lastModified: Date.parse(f.updated) });
}
