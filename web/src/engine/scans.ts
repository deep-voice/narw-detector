// Scan results kept in this browser (IndexedDB), by model and recording (recordings.fileKey): a
// recording added again, after a reload or with the rest of its folder, is not downloaded or
// scanned again. A whole NOAA folder takes hours; a reload must not lose them.
import type { Event } from "./recordings";

/** What a scan found: the fields a finished Rec holds (recordings.ts). */
export interface Scan {
  events: Event[];
  trace: { dt: number; values: number[] };
  table: string;
  format: object;
  channel: number;
  calls: number;
  duration: number;
  finished: string;
}

/** As stored: the trace's values in thousandths (they are rounded to them), two bytes each. */
type Stored = Omit<Scan, "trace"> & { trace: { dt: number; milli: Uint16Array } };

const STORE = "scans";
let db: Promise<IDBDatabase> | null = null;

function open() {
  db ??= new Promise((resolve, reject) => {
    const req = indexedDB.open("narw", 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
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

function done(tx: IDBTransaction) {
  return new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = tx.onabort = () => reject(tx.error);
  });
}
