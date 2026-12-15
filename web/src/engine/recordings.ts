// The recordings on the page, and the detector working through them one at a time in its worker.
import { create } from "zustand";
import { RECORDING } from "../lib/formats";
import { ARCHIVE_URL, download as fetchArchived, type ArchiveFile } from "./noaa";
import { workbenchTable } from "./pipeline.js";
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

/** A recording as it comes in: the file, its path within the folder it came in ("folder/sub/a.wav")
 *  or its name, and that folder when the browser can write into it (engine/folders.ts). */
export interface Entry {
  file: File;
  path: string;
  root?: FileSystemDirectoryHandle;
}

export interface Rec extends Omit<Entry, "file"> {
  id: string;
  /** The recording; one from NOAA's archive has it once downloaded. */
  file?: File;
  /** Where it is in NOAA's archive, for one from there (engine/noaa.ts). */
  archived?: ArchiveFile;
  state: "waiting" | "downloading" | "scanning" | "done" | "failed";
  progress: number;
  error?: string;
  /** Every merged event at or above the event floor. */
  events?: Event[];
  trace?: { dt: number; values: number[] };
  /** narw-detect's selection table. */
  table?: string;
  /** Raven Workbench's description of the file's audio, for its .raventable. */
  format?: object;
  /** The channel read, from 1: the first with sound (pipeline.js openAudio). */
  channel?: number;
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
  /** The Raven the download buttons make tables for. */
  raven: Raven;
}

/** Raven Pro reads selection tables (.selections.txt), Raven Annotate its own .raventable. */
export type Raven = "pro" | "annotate";
const EXT: Record<Raven, string> = { pro: ".selections.txt", annotate: ".raventable" };

export const useRecs = create<RecsState>(() => ({
  recs: [], model: "loading", modelError: "", config: null, skipped: 0,
  raven: localStorage.getItem("narw-raven") === "annotate" ? "annotate" : "pro",
}));
export const recs = useRecs.getState;
const set = useRecs.setState;

const OTHER_AUDIO = /\.(mp3|ogg|m4a|sud|x3)$/i;

export const recById = (id: string) => recs().recs.find((r) => r.id === id);
/** The browser's key for a file's saved review: the same file dropped again finds it. */
export const fileKey = (r: Rec) =>
  r.archived ? `${ARCHIVE_URL}${r.archived.name}|${r.archived.updated}` : `${r.file!.name}|${r.file!.size}|${r.file!.lastModified}`;
/** A scanned recording's tables, by their paths beside the recording's: narw-detect's selection
 *  table and Raven Workbench table, and the reviewed pair when it has a review. A page cannot
 *  know where a folder is on the computer, so the .raventable names the recording "~/" + its
 *  path; Raven Annotate, not finding it there, asks for the recording's folder once and saves
 *  the table with the real path. */
export function tablesOf(r: Rec, review?: string) {
  const stem = r.path.replace(/\.[^./]*$/, "");
  const kinds: [string, string][] = [["", r.table!], ...(review ? [[".reviewed", review] as [string, string]] : [])];
  return kinds.flatMap(([kind, text]) => (["pro", "annotate"] as const).map((raven) => (
    { path: `${stem}${kind}${EXT[raven]}`, text: forRaven(raven, r, text) })));
}

/** A selection table of the recording, as the given Raven reads it. */
const forRaven = (raven: Raven, r: Rec, table: string) =>
  raven === "pro" ? table : workbenchTable(table, `~/${r.path}`, r.format);

/** "folder/a.wav" -> "a.selections.txt" or "a.raventable" (".reviewed" before it for a review),
 *  for the Raven chosen: the file a download button gives. */
export const tableName = (path: string, reviewed = false) =>
  path.replace(/^.*\//, "").replace(/\.[^.]*$/, "") + (reviewed ? ".reviewed" : "") + EXT[recs().raven];

/** Downloads the recording's table, or the review's when given, for the Raven chosen. */
export function downloadTable(r: Rec, review?: string) {
  const { raven } = recs();
  const type = raven === "pro" ? "text/plain" : "application/json";
  download(tableName(r.path, review !== undefined), new Blob([forRaven(raven, r, review ?? r.table!)], { type }));
}

export function setRaven(raven: Raven) {
  localStorage.setItem("narw-raven", raven);
  set({ raven });
}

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
  if (rec.file) scan(rec.id, rec.file);
  else void downloadThenScan(rec.id, rec.archived!);
}

function scan(id: string, file: File) {
  update(id, { state: "scanning", progress: 0 });
  worker.postMessage({ type: "scan", id, file });
}

/** Stops the download under way, when its recording is removed. */
let stopDownload: AbortController | null = null;

async function downloadThenScan(id: string, archived: ArchiveFile) {
  update(id, { state: "downloading", progress: 0 });
  stopDownload = new AbortController();
  try {
    const file = await fetchArchived(archived, (progress) => update(id, { progress }), stopDownload.signal);
    update(id, { file });
    scan(id, file);
  } catch (e) {
    if (recById(id)) update(id, { state: "failed", error: `Could not download it. ${e instanceof Error ? e.message : e}` });
    running = null;
    next();
  }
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
      format: data.format, channel: data.channel, calls: data.calls, duration: data.duration, finished: new Date().toISOString(),
    });
  } else {
    update(data.id, { state: "failed", error: data.message });
  }
  letGo(data.id);
  running = null;
  next();
};

/** A recording from NOAA's archive lets its file go once it is scanned: a whole folder is
 *  hundreds of gigabytes. Opening it later downloads it again (fileOf). */
function letGo(id: string) {
  if (recById(id)?.archived) update(id, { file: undefined });
}

let counter = 0;

// Closing or reloading the page loses the scans and their tables (reviews are kept): ask first.
addEventListener("beforeunload", (e) => {
  if (recs().recs.some((r) => r.state !== "failed")) e.preventDefault();
});

/** Adds recordings (WAV, FLAC or AIFF) to the queue; other audio files are counted as skipped. */
export function addFiles(entries: Entry[]) {
  const fresh: Rec[] = entries
    .filter((e) => RECORDING.test(e.file.name))
    .map((e) => ({ ...e, id: `rec${++counter}`, state: "waiting", progress: 0 }));
  const skipped = entries.filter((e) => OTHER_AUDIO.test(e.file.name)).length;
  set((s) => ({ recs: [...s.recs, ...fresh], skipped: s.skipped + skipped }));
  next();
  return fresh;
}

/** Adds recordings from NOAA's archive; each is downloaded when its turn comes. */
export function addArchived(files: ArchiveFile[]) {
  const fresh: Rec[] = files.map((f) => ({ id: `rec${++counter}`, path: f.name, archived: f, state: "waiting", progress: 0 }));
  set((s) => ({ recs: [...s.recs, ...fresh] }));
  next();
  return fresh;
}

/** The recording's file. One from NOAA's archive is downloaded first, before the others, or
 *  again if it was scanned already. */
export function fileOf(id: string): Promise<File> {
  const now = recById(id);
  if (now?.archived && now.state === "done") return fetchArchived(now.archived, () => {});
  return new Promise((resolve, reject) => {
    const settled = () => {
      const r = recById(id);
      if (r?.file) resolve(r.file);
      else if (!r || r.state === "failed") reject(new Error(r?.error ?? "It was removed."));
      else return false;
      return true;
    };
    if (settled()) return;
    if (recById(id)!.state === "waiting") {
      first = [id, ...first.filter((x) => x !== id)];
      next();
    }
    const stop = useRecs.subscribe(() => settled() && stop());
  });
}

/** Scan this recording next, or again if it is done. */
export function scanFirst(id: string) {
  const rec = recById(id);
  if (rec?.state === "done" || rec?.state === "failed") update(id, { state: "waiting", progress: 0 });
  first = [id, ...first.filter((x) => x !== id)];
  next();
}

export function remove(id: string) {
  if (running === id && recById(id)?.state !== "downloading") return;
  set((s) => ({ recs: s.recs.filter((r) => r.id !== id) }));
  if (running === id) stopDownload?.abort();
}

export function download(name: string, blob: Blob) {
  const link = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}

/** Every finished recording's tables (tablesOf, with the reviews by recording id) in one ZIP
 *  file, in the folders of the recordings. A recording added twice gets "a (2).selections.txt". */
export function downloadAll(reviewed: Map<string, string>) {
  const seen = new Map<string, number>();
  const files = recs().recs.filter((r) => r.state === "done").flatMap((r) => {
    const n = (seen.get(r.path) ?? 0) + 1;
    seen.set(r.path, n);
    return tablesOf(r, reviewed.get(r.id)).map((t) => ({
      name: n > 1 ? t.path.replace(/(\.reviewed)?\.(selections\.txt|raventable)$/, ` (${n})$&`) : t.path,
      text: t.text,
    }));
  });
  download("narw_upcall_tables.zip", zipBlob(files));
}
