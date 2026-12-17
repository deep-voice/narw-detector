// What this browser keeps (IndexedDB): scan results by model and recording (recordings.fileKey),
// so a recording added again is not downloaded or scanned again, and the list itself (Session),
// so a reload puts it back. A whole NOAA folder takes hours; a reload must not lose them.
import type { ArchiveFile } from "./noaa";
import type { Event } from "./recordings";

/** What a scan found: the fields a finished Rec holds (recordings.ts). */
export interface Scan {
  events: Event[];
  trace: { dt: number; values: number[] };
  table: string;
  format: { sampleRate: number };
  channel: number;
  calls: number;
  duration: number;
  finished: string;
}

/** As stored: the trace's values in thousandths (they are rounded to them), two bytes each. */
type Stored = Omit<Scan, "trace"> & { trace: { dt: number; milli: Uint16Array } };

/** The recordings in the list, in order, and where the work stands. */
export interface Session {
  /** One from NOAA's archive, or one from a folder (an index in `roots`) by its path. */
  recs: ({ archived: ArchiveFile; chunk: number } | { root: number; path: string })[];
  roots: FileSystemDirectoryHandle[];
  /** The chunk under review. */
  chunk: number;
  /** The recording open in the viewer, by key. */
  open?: string;
  /** The 2 kHz copies on disk of the recordings from folders (recordings.copyName); a list saved
   *  before there were copies has none. */
  copies?: string[];
}

const STORE = "scans";
const SESSION = "session";
let db: Promise<IDBDatabase> | null = null;

function open() {
  db ??= new Promise((resolve, reject) => {
    const req = indexedDB.open("narw", 2);
    req.onupgradeneeded = () => {
      for (const name of [STORE, SESSION]) if (!req.result.objectStoreNames.contains(name)) req.result.createObjectStore(name);
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  return db;
}

const keyOf = (model: string, file: string) => `${model}|${file}`;

export async function saveScan(model: string, file: string, scan: Scan) {
  const stored: Stored = { ...scan, trace: { dt: scan.trace.dt, milli: Uint16Array.from(scan.trace.values, (v) => Math.round(v * 1000)) } };
  const tx = (await open()).transaction(STORE, "readwrite");
  tx.objectStore(STORE).put(stored, keyOf(model, file));
  return done(tx);
}

/** The saved scans of these recordings by this model, by recording key. */
export async function savedScans(model: string, files: string[]) {
  const tx = (await open()).transaction(STORE);
  const store = tx.objectStore(STORE);
  const found = new Map<string, Scan>();
  for (const file of files) {
    const req = store.get(keyOf(model, file));
    req.onsuccess = () => {
      const s = req.result as Stored | undefined;
      if (s) found.set(file, { ...s, trace: { dt: s.trace.dt, values: Array.from(s.trace.milli, (v) => v / 1000) } });
    };
  }
  await done(tx);
  return found;
}

export async function saveSession(session: Session) {
  const tx = (await open()).transaction(SESSION, "readwrite");
  tx.objectStore(SESSION).put(session, "list");
  return done(tx);
}

export async function loadSession() {
  const tx = (await open()).transaction(SESSION);
  const req = tx.objectStore(SESSION).get("list");
  await done(tx);
  return req.result as Session | undefined;
}

function done(tx: IDBTransaction) {
  return new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = tx.onabort = () => reject(tx.error);
  });
}
