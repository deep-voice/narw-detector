// Everything the viewer asks for, in one place: what needs the audio goes to the display worker,
// the detector's results come from the recordings queue, and reviews and preferences stay in this
// browser.
import type { SpecMeta, SpecParams } from "../lib/geometry";
import { pyRepr, pyRound } from "./pipeline.js";
import { downloadTable, fileKey, recById, scanFirst, tableName, tauNow, useRecs, type Rec } from "./recordings";

export interface Source {
  sid: string;
  /** The file's name, size and date: where its view is remembered. */
  url: string;
  name: string;
  sr: number;
  n_samples: number;
  duration: number;
  channels: number;
  /** The file's own sample rate; the viewer shows it at 2 kHz. */
  original_sr: number;
  /** How loud it usually is (dsp.loudnessDb), which sets playback; null if it is all silence. */
  loudness_db: number | null;
}
export interface Levels {
  floor_db: number;
  percentiles: Record<string, number>;
  hist: { lo: number; step: number; counts: number[] };
  bin_median: number[];
}
export interface BoxGeom {
  t0: number;
  t1: number;
  f0: number;
  f1: number;
}
export interface Measure {
  peak_hz: number;
  peak_t: number;
  sweep_hz_s: number | null;
  snr_db: number;
  contour: [number, number][];
}
export interface Model {
  id: string;
  name: string;
  description: string;
  threshold: number;
  floor: number;
  /** Its boxes' colour when it is not the model under review. */
  color: string;
  /** Results looked up, not computed: loaded on open, never reviewed by default. */
  reference: boolean;
  available: boolean;
  reason?: string;
}
export interface Detection extends BoxGeom {
  id: string;
  score: number;
  label: string;
}
export interface Run {
  model: string;
  created: string;
  threshold: number;
  detections: Detection[];
  trace?: { dt: number; values: number[] };
}
export interface RunState {
  state: "running" | "done" | "error";
  progress: number;
  detections: Detection[];
  cursor: number;
  trace_dt?: number;
  trace?: number[];
  error?: string;
}
export interface Mark extends BoxGeom {
  id: string;
  label: string;
  note: string;
}
export interface Review extends Partial<BoxGeom> {
  status?: "ok" | "no";
  label?: string;
  note?: string;
}
export interface Annotations {
  reviews: Record<string, Review>;
  marks: Mark[];
}

export const MODEL_ID = "narw";

// ---------------------------------------------------------------- the display worker

const display = new Worker(new URL("./display.worker.ts", import.meta.url), { type: "module" });
const pending = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void }>();
let calls = 0;
/** Called while a recording is read for the viewer, with the fraction read: only for the last
 *  one asked for, not one it replaced. */
export const reading = { sid: "", onProgress: (_fraction: number) => {} };

display.onmessage = ({ data }) => {
  if ("progress" in data) {
    if (data.sid === reading.sid) reading.onProgress(data.progress);
    return;
  }
  const p = pending.get(data.id);
  pending.delete(data.id);
  if (!p) return;
  if ("error" in data) p.reject(new Error(data.error));
  else p.resolve(data.value);
};

function call<T>(op: string, args: object, signal?: AbortSignal): Promise<T> {
  const id = ++calls;
  return new Promise<T>((resolve, reject) => {
    pending.set(id, { resolve, reject });
    display.postMessage({ id, op, args });
    signal?.addEventListener("abort", () => {
      display.postMessage({ cancel: id });
      pending.delete(id);
      reject(new DOMException("aborted", "AbortError"));
    });
  });
}

// ---------------------------------------------------------------- runs, reviews, export

function recOf(sid: string): Rec {
  const rec = recById(sid);
  if (!rec) throw new Error("that recording is no longer on the page");
  return rec;
}

function detectionsOf(rec: Rec): Detection[] {
  const { config } = useRecs.getState();
  return (rec.events ?? []).map(([t0, t1, score]) => ({
    id: `${MODEL_ID}:${Math.round(t0 * 1000)}`, t0, t1, f0: config!.low_hz, f1: config!.high_hz, score,
    label: "upcall",
  }));
}

function runOf(rec: Rec): Run | null {
  const { config } = useRecs.getState();
  if (rec.state !== "done" || !config) return null;
  return { model: MODEL_ID, created: rec.finished!, threshold: config.tau, detections: detectionsOf(rec), trace: rec.trace };
}

const reviewKey = (rec: Rec) => `narw-review:${fileKey(rec)}`;

function annotationsOf(rec: Rec): Annotations {
  const saved = localStorage.getItem(reviewKey(rec));
  return saved ? JSON.parse(saved) : { reviews: {}, marks: [] };
}

const STATUS = { ok: "accepted", no: "rejected" } as const;
/** As pandas writes a rounded float: 50.0, 2.2078. */
const num = (v: number, digits: number) => pyRepr(pyRound(v, digits));

/** The review table: the detections at or above the threshold plus every one reviewed,
 *  with the reviewer's edits, and the reviewer's own marks, in time order. Raven's columns, then
 *  Score, Status (accepted, rejected or unreviewed), Source and Notes. */
function reviewTable(rec: Rec) {
  const run = runOf(rec);
  const ann = annotationsOf(rec);
  const rows: { t0: number; t1: number; f0: number; f1: number; label: string; score: string; status: string; source: string; note: string }[] = [];
  for (const m of ann.marks) rows.push({ ...m, score: "", status: "accepted", source: "manual", note: m.note });
  for (const d of run?.detections ?? []) {
    const r = ann.reviews[d.id];
    if (d.score < tauNow() && !r?.status) continue;
    rows.push({
      t0: r?.t0 ?? d.t0, t1: r?.t1 ?? d.t1, f0: r?.f0 ?? d.f0, f1: r?.f1 ?? d.f1, label: r?.label ?? d.label,
      score: num(d.score, 4), status: r?.status ? STATUS[r.status] : "unreviewed", source: MODEL_ID,
      note: r?.note ?? "",
    });
  }
  rows.sort((a, b) => a.t0 - b.t0);
  const head = ["Selection", "View", "Channel", "Begin Time (s)", "End Time (s)", "Low Freq (Hz)", "High Freq (Hz)",
    "Tags", "Score", "Status", "Source", "Notes"];
  const clean = (s: string) => s.replace(/[\t\n\r]+/g, " ");
  const lines = rows.map((r, i) => [i + 1, "Spectrogram 1", rec.channel ?? 1, num(r.t0, 4), num(r.t1, 4),
    num(r.f0, 2), num(r.f1, 2), clean(r.label), r.score, r.status, r.source, clean(r.note)].join("\t"));
  return { text: [head.join("\t"), ...lines].join("\n") + "\n", rows: rows.length };
}

/** The review tables of the scanned recordings that have a review (a verdict, an edit or a mark),
 *  by recording id. */
export function reviewedTables() {
  const out = new Map<string, string>();
  for (const rec of useRecs.getState().recs) {
    const ann = annotationsOf(rec);
    if (rec.state === "done" && (ann.marks.length || Object.keys(ann.reviews).length)) {
      out.set(rec.id, reviewTable(rec).text);
    }
  }
  return out;
}

// ---------------------------------------------------------------- the API

export const api = {
  /** Reads the recording's file (fileOf) for the viewer. */
  open: async (sid: string, file: File): Promise<Source> => {
    const rec = recOf(sid);
    const opened = await call<Omit<Source, "sid" | "url" | "name">>("open", { sid, file });
    // A recording from the archive may be read from its 2 kHz copy: its own rate is the scan's.
    return { sid, url: fileKey(rec), name: rec.path, ...opened, original_sr: rec.format?.sampleRate ?? opened.original_sr };
  },
  meta: (sid: string, spec: SpecParams) => call<SpecMeta>("meta", { sid, spec }),
  levels: (sid: string, spec: SpecParams) => call<Levels>("levels", { sid, spec }),
  tile: (sid: string, spec: SpecParams, level: number, index: number, background: boolean, signal?: AbortSignal) =>
    call<Uint16Array>("tile", { sid, spec, level, index, background }, signal),
  crop: (sid: string, spec: SpecParams, g: BoxGeom, w: number, h: number, flat = false) =>
    call<Uint16Array>("crop", { sid, spec, g, w, h, flat }),
  wave: (sid: string, t0: number, t1: number, cols: number, signal?: AbortSignal) =>
    call<Float32Array>("wave", { sid, t0, t1, cols }, signal),
  pcm: (sid: string, t0: number, t1: number, signal?: AbortSignal) =>
    call<{ rate: number; data: Float32Array<ArrayBuffer> }>("pcm", { sid, t0, t1 }, signal),
  grow: (sid: string, spec: SpecParams, t: number, f: number, rt?: number, rf?: number) =>
    call<BoxGeom | null>("grow", { sid, spec, t, f, rt, rf }),
  measure: (sid: string, spec: SpecParams, g: BoxGeom) => call<Measure>("measure", { sid, spec, g }),
  /** The whole recording at 2 kHz, as the viewer holds it. */
  audio: (sid: string) => call<Float32Array<ArrayBuffer>>("audio", { sid }),

  models: async (): Promise<Model[]> => {
    const { config, model, modelError } = useRecs.getState();
    return [{
      id: MODEL_ID, name: "NARW upcall detector", description: "Runs in this browser tab",
      threshold: config?.tau ?? 0.5, floor: config?.event_floor ?? 0.4, color: "#fbbf24", reference: false,
      available: model === "ready", reason: model === "failed" ? modelError : "The model is loading",
    }];
  },
  /** Scans the recording first (again, if it was scanned). The job is the recording. */
  run: async (sid: string, _model: string) => {
    scanFirst(sid);
    return { job: sid };
  },
  runState: async (job: string, cursor: number): Promise<RunState> => {
    const rec = recOf(job);
    if (rec.state === "failed") return { state: "error", progress: 0, detections: [], cursor, error: rec.error };
    if (rec.state !== "done") return { state: "running", progress: rec.progress, detections: [], cursor };
    return { state: "done", progress: 1, detections: cursor ? [] : detectionsOf(rec), cursor: 1,
             trace_dt: rec.trace?.dt, trace: cursor ? [] : rec.trace?.values };
  },
  detections: async (sid: string) => {
    const run = runOf(recOf(sid));
    return { runs: run ? [run] : [] };
  },
  annotations: async (sid: string) => annotationsOf(recOf(sid)),
  saveAnnotations: async (sid: string, ann: Annotations) => {
    localStorage.setItem(reviewKey(recOf(sid)), JSON.stringify(ann));
    return { ok: true };
  },
  /** Downloads the review table, for the Raven chosen. */
  exportRaven: async (sid: string) => {
    const rec = recOf(sid);
    const { text, rows } = reviewTable(rec);
    downloadTable(rec, text);
    return { path: tableName(rec.path, true), rows };
  },
  prefs: async () => JSON.parse(localStorage.getItem("narw-prefs") ?? "{}"),
  savePrefs: async (p: object) => localStorage.setItem("narw-prefs", JSON.stringify(p)),
};
