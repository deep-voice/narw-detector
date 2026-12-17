// The recordings on the page, and the detector working through them one at a time in its worker.
import { create } from "zustand";
import { RECORDING } from "../lib/formats";
import {
  ARCHIVE_URL, CHUNK_BYTES, canKeep, chunksOf, copiesBytes, download as fetchArchived, forget, forgetCopy, keep,
  keep2k, keepCopy, kept, keptCopy, keepOnly, keptName, type ArchiveFile,
} from "./noaa";
import { askToWrite, canWrite, copyOf, folderCopy, isOurs, toFolder, wav16 } from "./copies";
import { detections, selectionTable, workbenchTable } from "./pipeline.js";
import { saveSession, savedScans, saveScan, type Session } from "./scans";
import { zipBlob } from "./zip.js";

export interface Config {
  sample_rate: number;
  window_s: number;
  hop_s: number;
  event_floor: number;
  tau: number;
  low_hz: number;
  high_hz: number;
  /** The model's checksum: saved scans are by model (scans.ts). */
  onnx_sha256: string;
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
  /** One from the computer: its 2 kHz copy (copies.ts), kept after its scan or its first opening
   *  (keepLocalCopy), which the viewer reads in place of the original. `file` stays the original,
   *  for a new scan. */
  copy?: File;
  /** Where it is in NOAA's archive, for one from there (engine/noaa.ts). */
  archived?: ArchiveFile;
  /** Its chunk, for one from NOAA's archive (noaa.chunksOf): the audio of the chunk under review
   *  and of the next, scanned ahead, is kept; earlier chunks' is let go once scanned. */
  chunk?: number;
  state: "waiting" | "downloading" | "scanning" | "done" | "failed";
  progress: number;
  error?: string;
  /** Every merged event at or above the event floor. */
  events?: Event[];
  trace?: { dt: number; values: number[] };
  /** narw-detect's selection table. */
  table?: string;
  /** Raven Workbench's description of the file's audio, for its .raventable. */
  format?: { sampleRate: number };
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
  /** Only recordings with calls are listed, and stepped through. */
  withCalls: boolean;
  /** The threshold chosen in the viewer, for the tables and the call counts too; null for the
   *  model's own (config.tau). */
  tau: number | null;
  /** The chunk of NOAA's archive under review. */
  chunk: number;
  /** Folders whose recordings were in the list before a reload, which the browser must be
   *  allowed to read again (session.ts). */
  locked: Locked[];
}

export interface Locked {
  root: FileSystemDirectoryHandle;
  paths: string[];
}

/** Raven Pro reads selection tables (.selections.txt), Raven Annotate its own .raventable. */
export type Raven = "pro" | "annotate";
const EXT: Record<Raven, string> = { pro: ".selections.txt", annotate: ".raventable" };

export const useRecs = create<RecsState>(() => ({
  recs: [], model: "loading", modelError: "", config: null, skipped: 0, chunk: 1, locked: [],
  raven: localStorage.getItem("narw-raven") === "annotate" ? "annotate" : "pro",
  withCalls: localStorage.getItem("narw-with-calls") === "1",
  tau: localStorage.getItem("narw-tau") === null ? null : Number(localStorage.getItem("narw-tau")),
}));
export const recs = useRecs.getState;
const set = useRecs.setState;

const OTHER_AUDIO = /\.(mp3|ogg|m4a|sud|x3)$/i;

export const recById = (id: string) => recs().recs.find((r) => r.id === id);
/** The browser's key for a file's saved review: the same file dropped again finds it. */
export const fileKey = (r: Rec) =>
  r.archived ? `${ARCHIVE_URL}${r.archived.name}|${r.archived.updated}` : `${r.file!.name}|${r.file!.size}|${r.file!.lastModified}`;
/** The name in the browser's storage of the 2 kHz copy of a recording from the computer
 *  (noaa.keepCopy). */
export const copyName = (r: Rec) => encodeURIComponent(`computer|${fileKey(r)}`);
const COPIES = encodeURIComponent("computer|");
/** The browser's storage the copies of recordings from the computer may take (copies in their own
 *  folders do not count): as much as two chunks of NOAA's archive, about 280 hours of audio.
 *  Recordings past it keep none. */
const COPY_BYTES = 4e9;

/** A scanned recording's tables, by their paths beside the recording's: narw-detect's selection
 *  table and Raven Workbench table, and the reviewed pair when it has a review. A page cannot
 *  know where a folder is on the computer, so the .raventable names the recording "~/" + its
 *  path; Raven Annotate, not finding it there, asks for the recording's folder once and saves
 *  the table with the real path. */
export function tablesOf(r: Rec, review?: string) {
  const stem = r.path.replace(/\.[^./]*$/, "");
  const kinds: [string, string][] = [["", tableOf(r)], ...(review ? [[".reviewed", review] as [string, string]] : [])];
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
  download(tableName(r.path, review !== undefined), new Blob([forRaven(raven, r, review ?? tableOf(r))], { type }));
}

/** The threshold the tables and call counts use: the viewer's, else the model's. */
export const tauNow = (s: RecsState = recs()) => s.tau ?? s.config?.tau ?? 0.5;

/** A scanned recording's calls at the threshold. */
export const callsOf = (r: Rec, tau: number) => r.events!.filter((e) => e[2] >= tau).length;

/** narw-detect's selection table of a scanned recording, at the threshold: the scan's own table
 *  at the model's. */
export function tableOf(r: Rec) {
  const { config } = recs();
  const tau = tauNow();
  return tau === config!.tau ? r.table! : selectionTable(detections(r.events!, tau), config, r.channel);
}

export function setThreshold(tau: number) {
  const own = tau === recs().config?.tau;
  if (own) localStorage.removeItem("narw-tau");
  else localStorage.setItem("narw-tau", String(tau));
  set({ tau: own ? null : tau });
}

/** Whether the list shows this recording (withCalls): with it, only those with calls at tau. */
export const shown = (r: Rec, withCalls: boolean, tau: number) =>
  !withCalls || (r.state === "done" && callsOf(r, tau) > 0);

export function setWithCalls(withCalls: boolean) {
  localStorage.setItem("narw-with-calls", withCalls ? "1" : "0");
  set({ withCalls });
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

/** One recording is scanned at a time and, meanwhile, the next is downloaded: the model does not
 *  wait for the network. */
let scanning: string | null = null;
let fetching: string | null = null;
/** Recordings to scan before the others, most wanted first (the one open in the viewer). */
let first: string[] = [];

/** Saved scans being looked up: nothing starts until they are known. */
let restoring = 0;

/** Which waiting recording to take: dropped files first, then the chunk under review, then the
 *  next, then the ones left behind in earlier chunks. Later chunks wait. */
function rank(r: Rec, chunk: number) {
  if (r.chunk === undefined) return 0;
  if (r.chunk < chunk) return 3;
  return r.chunk <= chunk + 1 ? 1 + r.chunk - chunk : Infinity;
}

/** The waiting recording, among those `ok` takes, to take next: the most wanted, else by rank. */
function pick(ok: (r: Rec) => boolean) {
  const wanted = first.map(recById).find((r) => r?.state === "waiting" && ok(r));
  if (wanted) return wanted;
  const { chunk } = recs();
  let best: Rec | undefined;
  for (const r of recs().recs) {
    if (r.state === "waiting" && ok(r) && rank(r, chunk) < (best ? rank(best, chunk) : Infinity)) best = r;
  }
  return best;
}

function next() {
  if (restoring || recs().model !== "ready") return;
  const rec = scanning ? undefined : pick((r) => r.file !== undefined);
  if (rec) {
    scanning = rec.id;
    first = first.filter((id) => id !== rec.id);
    scan(rec.id, rec.file!);
  }
  if (fetching) return;
  // One download ahead of the scan: none while a downloaded recording waits for its turn, unless
  // the one open in the viewer needs it.
  const wanted = first.map(recById).find((r) => r?.state === "waiting" && !r.file);
  const ahead = recs().recs.some((r) => r.state === "waiting" && r.archived && r.file);
  const down = wanted ?? (ahead ? undefined : pick((r) => r.file === undefined));
  if (down) void fetchRec(down.id, down.archived!);
}

/** A recording from NOAA's archive comes back from its scan at 2 kHz too, to be kept in place of
 *  the original (reduce); scanned again from that copy, it keeps the original's channel and
 *  format in its tables. One from the computer comes back at 2 kHz too, to be kept beside the
 *  original (keepLocalCopy). */
function scan(id: string, file: File) {
  const r = recById(id)!;
  const copy = r.archived !== undefined && file.size !== r.archived.size;
  update(id, { state: "scanning", progress: 0 });
  worker.postMessage({
    type: "scan", id, file, keep2k: r.archived ? !copy : wantsCopy(r),
    original: copy ? { format: r.format, channel: r.channel } : undefined,
  });
}

/** Stops the download under way, when its recording is removed. */
let stopDownload: AbortController | null = null;

/** Downloads a recording from NOAA's archive (to disk: noaa.keep); it then waits for its scan. */
async function fetchRec(id: string, archived: ArchiveFile) {
  fetching = id;
  update(id, { state: "downloading", progress: 0 });
  stopDownload = new AbortController();
  try {
    const file = (await kept(archived)) ?? (await keep(archived, (progress) => update(id, { progress }), stopDownload.signal));
    if (recById(id)) update(id, { state: "waiting", progress: 0, file });
  } catch (e) {
    if (recById(id)) update(id, { state: "failed", error: `Could not download it. ${e instanceof Error ? e.message : e}` });
  } finally {
    fetching = null;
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
    const scan = {
      events: data.events, trace: data.trace, table: data.table, format: data.format, channel: data.channel,
      calls: data.calls, duration: data.duration, finished: new Date().toISOString(),
    };
    update(data.id, { state: "done", progress: 1, ...scan });
    const rec = recById(data.id);
    if (rec) void saveScan(recs().config!.onnx_sha256, fileKey(rec), scan).catch(() => {});
  } else {
    update(data.id, { state: "failed", error: data.message });
  }
  letGo(data.id);
  const done = recById(data.id);
  if (data.audio2k && done?.file) void (done.archived ? reduce : keepLocalCopy)(data.id, data.audio2k);
  scanning = null;
  next();
};

/** Keeps the scanned recording at 2 kHz in place of its original (noaa.keep2k). */
async function reduce(id: string, audio2k: Float32Array<ArrayBuffer>) {
  const f = recById(id)!.archived!;
  const file = await keep2k(f, audio2k).catch(() => null);
  if (!file) return; // the original stays
  const r = recById(id);
  if (r?.file && r.chunk! >= recs().chunk) update(id, { file });
  else void forget(f); // removed, or its chunk let go, meanwhile
}

/** The recordings from the computer in the list whose copy has this name: the same file added
 *  twice shares one. */
const sharing = (name: string) => recs().recs.filter((r) => !r.archived && copyName(r) === name);

/** Whether a recording from the computer still wants its 2 kHz copy. */
const wantsCopy = (r: Rec) => !r.archived && !r.copy && (canKeep || r.root !== undefined);

/** Whether `bytes` more of copies fit in the browser's storage (COPY_BYTES). */
const roomFor = async (bytes: number) => (await copiesBytes(COPIES)) + bytes <= COPY_BYTES;

/** Whether a recording's copy can go into its own folder now. */
const toItsFolder = async (r: Rec) => r.root !== undefined && (await canWrite(r.root));

/** The copies being written, by name: the scan's and the viewer's may come together. */
const writing = new Map<string, Promise<File | null>>();

/** Writes the copy into the recording's folder if the page may write there, else (or if that
 *  fails) into the browser's storage if there is room. */
function writeCopy(r: Rec, audio2k: Float32Array<ArrayBuffer>) {
  const name = copyName(r);
  const wav = wav16(audio2k, fileKey(r));
  const written = (async () => {
    const inFolder = (await toItsFolder(r)) ? await toFolder(r.root!, r.path, wav).catch(() => null) : null;
    return inFolder ?? (canKeep && (await roomFor(wav.size)) ? keepCopy(name, wav) : null);
  })()
    .catch(() => null)
    .finally(() => writing.delete(name));
  writing.set(name, written);
  return written;
}

/** Keeps a recording from the computer at 2 kHz too (writeCopy), from its scan or the viewer: it
 *  then opens in about a second instead of decoding the original again. */
async function keepLocalCopy(id: string, audio2k: Float32Array<ArrayBuffer>) {
  const r = recById(id)!;
  const name = copyName(r);
  const copy = await (sharing(name).find((x) => x.copy)?.copy ?? writing.get(name) ?? writeCopy(r, audio2k));
  if (!copy) return;
  if (recById(id)) update(id, { copy });
  else if (!sharing(name).length) void forgetCopy(name); // removed meanwhile
}

/** A recording from the computer opened without a copy keeps the viewer's audio (`audio`) as
 *  one: added again, or after a reload, its scan comes back and it is not scanned again. */
export async function copyFromViewer(id: string, samples: number, audio: () => Promise<Float32Array<ArrayBuffer>>) {
  const r = recById(id);
  if (!r || !wantsCopy(r) || writing.has(copyName(r))) return;
  if (!(await toItsFolder(r)) && !(canKeep && (await roomFor(2 * samples)))) return;
  await keepLocalCopy(id, await audio());
}

/** A recording from a chunk before the one under review lets its file go once it is scanned.
 *  Opening it later downloads it again (fileOf). */
function letGo(id: string) {
  const r = recById(id);
  if (r?.chunk === undefined || r.chunk >= recs().chunk) return;
  update(id, { file: undefined });
  void forget(r.archived!);
}

/** Makes chunk `c` the one under review: the chunks before it delete their audio (their tables
 *  and reviews stay), and the one after it is scanned ahead. */
export function reviewChunk(c: number) {
  // The one being scanned keeps its file until it is done (letGo).
  const gone = recs().recs.filter((r) => r.chunk !== undefined && r.chunk < c && r.file && r.id !== scanning);
  const ids = new Set(gone.map((r) => r.id));
  set((s) => ({ chunk: c, recs: s.recs.map((r) => (ids.has(r.id) ? { ...r, file: undefined } : r)) }));
  for (const r of gone) void forget(r.archived!);
  next();
}

/** The chunks' numbers so far, for the next add. */
let chunks = 0;

/** Finds what was scanned of these recordings before (scans.ts). Added recordings then go on from
 *  the first chunk with something left to scan: it is scanned ahead, and the one before it is
 *  under review. A list put back after a reload stays at the chunk it was at. */
async function restore(fresh: Rec[], moveOn = true) {
  restoring++;
  try {
    await findCopies(fresh);
    const model = await modelReady();
    const saved = await savedScans(model, fresh.map(fileKey));
    if (saved.size) {
      set((s) => ({ recs: s.recs.map((r) => {
        const scan = r.state === "waiting" ? saved.get(fileKey(r)) : undefined;
        return scan ? { ...r, ...scan, state: "done", progress: 1 } : r;
      }) }));
    }
  } catch {
    /* none could be read: they are scanned again */
  } finally {
    restoring--;
  }
  const left = recs().recs.filter((r) => r.chunk !== undefined && r.state !== "done" && r.state !== "failed");
  const firstLeft = Math.min(...left.map((r) => r.chunk!));
  if (moveOn && left.length && firstLeft - 1 > recs().chunk) reviewChunk(firstLeft - 1);
  else next();
}

/** The copy lookups (findCopies) not yet done, by recording id: an opening waits for its
 *  recording's (fileOf), or it reads the original while its copy is being found. */
const lookups = new Map<string, Promise<void>>();

/** Recordings from the computer take the 2 kHz copies kept by an earlier scan or opening: in their
 *  folder, else in the browser's storage. A copy of an earlier version of the file is not taken,
 *  and one that cannot be read is not either. */
function findCopies(fresh: Rec[]) {
  return Promise.all(fresh.filter((r) => !r.archived).map((r) => {
    const lookup = copyFor(r)
      .then((copy) => { if (copy && recById(r.id)) update(r.id, { copy }); }, () => {})
      .finally(() => lookups.delete(r.id));
    lookups.set(r.id, lookup);
    return lookup;
  }));
}

async function copyFor(r: Rec) {
  const inFolder = r.root && (await folderCopy(r.root, r.path, fileKey(r)));
  if (inFolder) return inFolder;
  const stored = await keptCopy(copyName(r));
  return stored && (await copyOf(stored)) === fileKey(r) ? stored : null;
}

function modelReady() {
  return new Promise<string>((resolve) => {
    const settled = () => recs().model === "ready" && (resolve(recs().config!.onnx_sha256), true);
    if (settled()) return;
    const stop = useRecs.subscribe(() => settled() && stop());
  });
}

let counter = 0;

// Closing or reloading the page puts the list back (session.ts), but for recordings given one by
// one rather than from a folder or NOAA's archive: ask first if there are any.
addEventListener("beforeunload", (e) => {
  if (recs().recs.some((r) => !r.archived && !r.root)) e.preventDefault();
});

/** Adds recordings (WAV, FLAC or AIFF) to the queue; other audio files are counted as skipped. */
export function addFiles(entries: Entry[]) {
  const fresh: Rec[] = entries
    .filter((e) => RECORDING.test(e.file.name) && !isOurs(e.path))
    .map((e) => ({ ...e, id: `rec${++counter}`, state: "waiting", progress: 0 }));
  const skipped = entries.filter((e) => OTHER_AUDIO.test(e.file.name)).length;
  set((s) => ({ recs: [...s.recs, ...fresh], skipped: s.skipped + skipped }));
  askToWriteInto(fresh);
  void restore(fresh);
  return fresh;
}

/** Asks to write into the recordings' folders, for their copies (copies.askToWrite). */
function askToWriteInto(fresh: Rec[]) {
  for (const root of new Set(fresh.flatMap((r) => r.root ?? []))) void askToWrite(root);
}

/** Adds recordings from NOAA's archive, in chunks (noaa.chunksOf); each is downloaded when its
 *  turn comes. */
export function addArchived(files: ArchiveFile[]) {
  // They fill the last chunk first, if it is not behind the one under review: a second add does
  // not start a chunk of its own, whose opening would delete the first one's audio.
  const last = chunks >= recs().chunk ? chunks : 0;
  const used = recs().recs.reduce((n, r) => n + (last && r.chunk === last ? r.archived!.size : 0), 0);
  const of = chunksOf([used, ...files.map((f) => f.size)], CHUNK_BYTES).slice(1);
  const base = last || chunks + 1;
  const fresh: Rec[] = files.map((f, i) => (
    { id: `rec${++counter}`, path: f.name, archived: f, chunk: base + of[i], state: "waiting", progress: 0 }));
  chunks = base + of[of.length - 1];
  set((s) => ({ recs: [...s.recs, ...fresh] }));
  void restore(fresh);
  return fresh;
}

/** The recording's file. Opening one in a later chunk of NOAA's archive moves on to that chunk.
 *  One not yet downloaded is downloaded before the others; one whose audio was let go is
 *  downloaded again. */
export async function fileOf(id: string): Promise<File> {
  const wanted = recById(id);
  if (wanted?.state === "waiting") first = [id, ...first.filter((x) => x !== id)];
  if (wanted?.chunk !== undefined && wanted.chunk > recs().chunk) reviewChunk(wanted.chunk);
  else next();
  await lookups.get(id);
  return new Promise((resolve, reject) => {
    const settled = () => {
      const r = recById(id);
      if (r?.file) resolve(r.copy ?? r.file);
      else if (r?.archived && r.state === "done") downloadAgain(r).then(resolve, reject);
      else if (!r || r.state === "failed") reject(new Error(r?.error ?? "It was removed."));
      else return false;
      return true;
    };
    if (settled()) return;
    const stop = useRecs.subscribe(() => settled() && stop());
  });
}

/** A scanned recording's audio, downloaded again; kept if its chunk's audio still is. */
async function downloadAgain(r: Rec) {
  if (r.chunk! < recs().chunk) return fetchArchived(r.archived!, () => {});
  const file = (await kept(r.archived!)) ?? (await keep(r.archived!, () => {}));
  update(r.id, { file });
  return file;
}

/** Scan this recording next, or again if it is done. */
export function scanFirst(id: string) {
  const rec = recById(id);
  if (rec?.state === "done" || rec?.state === "failed") update(id, { state: "waiting", progress: 0 });
  first = [id, ...first.filter((x) => x !== id)];
  next();
}

export function remove(id: string) {
  const r = recById(id);
  if (scanning === id) return;
  set((s) => ({ recs: s.recs.filter((x) => x.id !== id) }));
  if (fetching === id) stopDownload?.abort();
  else if (r?.archived) void forget(r.archived);
  else if (r) forgetLocalCopy(copyName(r));
}

function forgetLocalCopy(name: string) {
  held.delete(name);
  if (!sharing(name).length) void forgetCopy(name);
}

/** Empties the list, folders waiting to be opened again included: the download under way stops
 *  and every recording kept on disk is deleted, copies included. A scan under way runs to its end,
 *  and its result is dropped. Saved scans and reviews stay, so a recording added again is not
 *  scanned again. */
export function clearList() {
  stopDownload?.abort();
  first = [];
  chunks = 0;
  openKey = undefined;
  held = new Set();
  set({ recs: [], locked: [], chunk: 1, skipped: 0 });
  void keepOnly(new Set());
}

// ---------------------------------------------------------------- the list, kept for a reload

/** The recording open in the viewer, by key: a reload opens it again. */
let openKey: string | undefined;

/** The copies (copyName) kept for recordings in folders the browser must be allowed to read
 *  again (locked), which have no file to name them by yet. */
let held = new Set<string>();

export function rememberOpen(id: string) {
  const r = recById(id);
  openKey = r && fileKey(r);
  saveSoon();
}

let saveTimer = 0;
function saveSoon() {
  clearTimeout(saveTimer);
  saveTimer = window.setTimeout(() => void saveSession(sessionNow()).catch(() => {}), 500);
}

/** The list as a reload puts it back: recordings from NOAA's archive, and those from folders the
 *  browser can be allowed to read again. Files given one by one cannot be. */
function sessionNow(): Session {
  const roots: FileSystemDirectoryHandle[] = [];
  const rootOf = (root: FileSystemDirectoryHandle) => {
    const i = roots.indexOf(root);
    return i < 0 ? roots.push(root) - 1 : i;
  };
  const list: Session["recs"] = [];
  const copies = new Set(held);
  for (const r of recs().recs) {
    if (r.archived) list.push({ archived: r.archived, chunk: r.chunk! });
    else if (r.root) {
      list.push({ root: rootOf(r.root), path: r.path });
      copies.add(copyName(r));
    }
  }
  for (const { root, paths } of recs().locked) for (const path of paths) list.push({ root: rootOf(root), path });
  return { recs: list, roots, chunk: recs().chunk, open: openKey, copies: [...copies] };
}

useRecs.subscribe((now, before) => {
  if (now.recs.length !== before.recs.length || now.chunk !== before.chunk || now.locked !== before.locked) saveSoon();
});

/** Puts a saved list back (session.ts): the chunks under review and ahead take their audio from
 *  disk, and so do recordings from the computer their copies; the rest of the disk is cleared
 *  (the copies saved with the list, `copies`, stay while a folder is locked), and saved scans come
 *  back (`scans`, once the model is loaded). */
export async function restoreList(items: Omit<Rec, "id">[], chunk: number, locked: Locked[], copies: string[], open?: string) {
  chunks = Math.max(0, ...items.map((r) => r.chunk ?? 0));
  openKey = open;
  held = new Set(locked.length ? copies : []);
  const keepNames = new Set(held);
  const fresh = await Promise.all(items.map(async (r): Promise<Rec> => {
    const rec: Rec = { ...r, id: `rec${++counter}` };
    if (r.chunk !== undefined && r.chunk >= chunk && r.chunk <= chunk + 1) {
      keepNames.add(keptName(r.archived!));
      rec.file = (await kept(r.archived!)) ?? undefined;
    }
    if (!r.archived) keepNames.add(copyName(rec));
    return rec;
  }));
  void keepOnly(keepNames);
  set({ recs: fresh, chunk, locked });
  askToWriteInto(fresh);
  return { fresh, scans: restore(fresh, false) };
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
