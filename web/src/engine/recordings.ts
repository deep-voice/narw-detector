// The recordings on the page, and the detector working through them one at a time in its worker.
import { create } from "zustand";
import { zipBlob } from "./zip.js";

export interface Config {
  sample_rate: number;
  window_s: number;
  hop_s: number;
  event_floor: number;
  tau: number;
  low_hz: number;
  high_hz: number;
}

export type Event = [t0: number, t1: number, confidence: number];

export interface Rec {
  id: string;
  file: File;
  /** Where it was in the dropped folder, or its name. */
  path: string;
  state: "waiting" | "scanning" | "done" | "failed";
  progress: number;
  error?: string;
  /** Every merged event at or above the event floor. */
  events?: Event[];
  trace?: { dt: number; values: number[] };
  /** narw-detect's selection table. */
  table?: string;
  calls?: number;
  duration?: number;
  finished?: string;
}

interface RecsState {
  recs: Rec[];
  model: "loading" | "ready" | "failed";
  modelError: string;
  config: Config | null;
  /** Audio files that are not WAV, FLAC or AIFF, left out. */
  skipped: number;
}

export const useRecs = create<RecsState>(() => ({
  recs: [], model: "loading", modelError: "", config: null, skipped: 0,
}));
export const recs = useRecs.getState;
const set = useRecs.setState;

export const RECORDING = /\.(wave?|flac|aiff?|aifc)$/i;
const OTHER_AUDIO = /\.(mp3|ogg|m4a|sud|x3)$/i;

export const recById = (id: string) => recs().recs.find((r) => r.id === id);
/** The browser's key for a file's saved review: the same file dropped again finds it. */
export const fileKey = (r: Rec) => `${r.file.name}|${r.file.size}|${r.file.lastModified}`;
/** "deployment/a.wav" -> "deployment/a.selections.txt", as narw-detect names its tables. */
export const tableName = (path: string) => path.replace(/\.[^./]*$/, "") + ".selections.txt";

function update(id: string, patch: Partial<Rec>) {
  set((s) => ({ recs: s.recs.map((r) => (r.id === id ? { ...r, ...patch } : r)) }));
}

const worker = new Worker(new URL("./detector.worker.js", import.meta.url), { type: "module" });
worker.postMessage({ type: "init", base: new URL(`${import.meta.env.BASE_URL}model/`, location.href).href });

let running: string | null = null;
/** Recordings to scan before the others, most wanted first (the one open in the viewer). */
let first: string[] = [];

function next() {
  if (running || recs().model !== "ready") return;
  const waiting = recs().recs.filter((r) => r.state === "waiting");
  const rec = first.map(recById).find((r) => r?.state === "waiting") ?? waiting[0];
  if (!rec) return;
  running = rec.id;
  first = first.filter((id) => id !== rec.id);
  update(rec.id, { state: "scanning", progress: 0 });
  worker.postMessage({ type: "scan", id: rec.id, file: rec.file });
}

worker.onmessage = ({ data }) => {
  if (data.type === "ready") {
    set({ model: "ready", config: data.config });
    return next();
  }
  if (data.type === "failed") return set({ model: "failed", modelError: data.message });
  if (data.type === "progress") return update(data.id, { progress: data.done / data.total });
  if (data.type === "done") {
    update(data.id, {
      state: "done", progress: 1, events: data.events, trace: data.trace, table: data.table,
      calls: data.calls, duration: data.duration, finished: new Date().toISOString(),
    });
  } else {
    update(data.id, { state: "failed", error: data.message });
  }
  running = null;
  next();
};

let counter = 0;

// Closing or reloading the page loses the scans and their tables (reviews are kept): ask first.
addEventListener("beforeunload", (e) => {
  if (recs().recs.some((r) => r.state !== "failed")) e.preventDefault();
});

/** Adds recordings (WAV, FLAC or AIFF) to the queue; other audio files are counted as skipped. */
export function addFiles(entries: { file: File; path: string }[]) {
  const fresh: Rec[] = entries
    .filter((e) => RECORDING.test(e.file.name))
    .map((e) => ({ id: `rec${++counter}`, file: e.file, path: e.path, state: "waiting", progress: 0 }));
  const skipped = entries.filter((e) => OTHER_AUDIO.test(e.file.name)).length;
  set((s) => ({ recs: [...s.recs, ...fresh], skipped: s.skipped + skipped }));
  next();
  return fresh;
}

/** Scan this recording next, or again if it is done. */
export function scanFirst(id: string) {
  const rec = recById(id);
  if (rec?.state === "done" || rec?.state === "failed") update(id, { state: "waiting", progress: 0 });
  first = [id, ...first.filter((x) => x !== id)];
  next();
}

export function remove(id: string) {
  if (running === id) return;
  set((s) => ({ recs: s.recs.filter((r) => r.id !== id) }));
}

export function download(name: string, blob: Blob) {
  const link = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}

/** Every finished recording's table in one ZIP file, in the folders of the recordings, with the
 *  reviewed table (by recording id) beside it where there is one. */
export function downloadAll(reviewed: Map<string, string>) {
  const seen = new Map<string, number>();
  const files = recs().recs.filter((r) => r.state === "done").flatMap((r) => {
    let name = tableName(r.path);
    const n = (seen.get(name) ?? 0) + 1;
    seen.set(name, n);
    if (n > 1) name = name.replace(/\.selections\.txt$/, ` (${n}).selections.txt`);
    const review = reviewed.get(r.id);
    return [{ name, text: r.table! },
            ...(review ? [{ name: name.replace(/\.selections\.txt$/, ".reviewed.selections.txt"), text: review }] : [])];
  });
  download("narw_upcall_tables.zip", zipBlob(files));
}

/** Every file under a dropped file or folder, with its path. */
async function entryFiles(entry: FileSystemEntry): Promise<{ file: File; path: string }[]> {
  if (entry.isFile) {
    const file = await new Promise<File>((resolve, reject) => (entry as FileSystemFileEntry).file(resolve, reject));
    return [{ file, path: entry.fullPath.replace(/^\//, "") }];
  }
  const reader = (entry as FileSystemDirectoryEntry).createReader();
  const out: { file: File; path: string }[] = [];
  for (;;) {
    const batch = await new Promise<FileSystemEntry[]>((resolve, reject) => reader.readEntries(resolve, reject));
    if (!batch.length) return out;
    for (const e of batch) out.push(...(await entryFiles(e)));
  }
}

/** The files in a drop of files or folders. */
export async function filesOfDrop(data: DataTransfer) {
  // Read every item now: the drop's data is gone once its event handler returns.
  const items = [...data.items].filter((i) => i.kind === "file")
    .map((i) => ({ entry: i.webkitGetAsEntry(), file: i.getAsFile() }));
  const lists = await Promise.all(items.map(({ entry, file }) =>
    entry ? entryFiles(entry) : file ? [{ file, path: file.name }] : []));
  return lists.flat();
}

/** The recordings chosen in a file input (one file, several, or a folder). */
export const filesOfInput = (input: HTMLInputElement) =>
  [...(input.files ?? [])].map((file) => ({ file, path: file.webkitRelativePath || file.name }));
