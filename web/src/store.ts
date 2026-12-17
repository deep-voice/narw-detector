// App state and every action that changes it. Panels subscribe with `useApp`; the stage reads
// `app()` from its draw loop.
import type { CSSProperties } from "react";
import { create } from "zustand";
import {
  api,
  MODEL_ID,
  reading,
  type Annotations,
  type BoxGeom,
  type Levels,
  type Mark,
  type Model,
  type Review,
  type Run,
  type Source,
} from "./engine/api";
import {
  clearList, copyFromViewer, fileOf, recById, recs, rememberOpen, remove, setThreshold, shown, tauNow, useRecs,
} from "./engine/recordings";
import type { SpecMeta, SpecParams } from "./lib/geometry";
import { note } from "./engine/report";
import { prefs, rememberView, savePrefs } from "./prefs";
import { view } from "./stage/view";

export type Status = "new" | "ok" | "no";
/** One box on screen: a detection of the model under review, of a reference model, or a mark. */
export interface Box extends BoxGeom {
  id: string;
  score: number;
  label: string;
  status: Status;
  src: "model" | "ref" | "user";
  model?: string;
  /** A reference model's own colour. */
  color?: string;
  note: string;
  /** A box of the other kind overlaps this one in time. */
  pair: boolean;
  /** Under the display threshold and not yet reviewed. */
  below: boolean;
}

const RANGE_DB = 45;

const hopOf = (nfft: number, overlap: number) => Math.max(1, Math.round(nfft * (1 - overlap)));

export interface AppState {
  source: Source | null;
  busy: string | null;
  spec: SpecParams;
  overlap: number;
  meta: SpecMeta | null;
  levels: Levels | null;
  disp: { loDb: number; hiDb: number; auto: boolean; cmap: string; flat: boolean };
  lay: { wave: boolean; slice: boolean; contour: boolean; marks: boolean };
  models: Model[];
  runs: Run[];
  primary: string | null;
  hidden: Record<string, boolean>;
  taus: Record<string, number>;
  /** Why a model loaded on open could not run on this recording. */
  failed: Record<string, string>;
  job: { id: string; model: string; progress: number } | null;
  ann: Annotations;
  undo: Annotations[];
  sel: string | null;
  tab: "call" | "view" | "models";
  filter: "all" | "new" | "dis";
  speed: number;
  louderDb: number;
  solo: boolean;
  playing: boolean;
  gallery: boolean;
  palette: boolean;
  help: boolean;
  /** The bug report, open (Report.tsx). */
  report: boolean;
  /** NOAA's archive, open to choose recordings from. */
  archive: boolean;
  /** The labels offered for a box (prefs.labels). */
  labels: string[];
  toast: { msg: string; n: number };
  stamps: number[];
}

export const useApp = create<AppState>(() => ({
  source: null,
  busy: null,
  spec: { nfft: prefs.nfft, hop: hopOf(prefs.nfft, prefs.overlap), window: prefs.window, pad: prefs.pad },
  overlap: prefs.overlap,
  meta: null,
  levels: null,
  disp: { loDb: -90, hiDb: -45, auto: true, cmap: prefs.cmap, flat: false },
  lay: { wave: true, slice: true, contour: true, marks: true },
  models: [],
  runs: [],
  primary: null,
  hidden: {},
  // The detector's threshold, as chosen before (recordings.ts keeps it for the tables).
  taus: recs().tau === null ? {} : ({ [MODEL_ID]: recs().tau } as Record<string, number>),
  failed: {},
  job: null,
  ann: { reviews: {}, marks: [] },
  undo: [],
  sel: null,
  tab: "view",
  filter: "all",
  speed: prefs.playSpeed,
  louderDb: prefs.louderDb,
  solo: false,
  playing: false,
  gallery: false,
  palette: false,
  help: false,
  archive: false,
  report: false,
  labels: prefs.labels,
  toast: { msg: "", n: 0 },
  stamps: [],
}));

export const app = useApp.getState;
const set = useApp.setState;

export function toast(msg: string) {
  note(msg);
  set((s) => ({ toast: { msg, n: s.toast.n + 1 } }));
}

function fail(what: string, e: unknown) {
  toast(`${what}. ${e instanceof Error ? e.message : String(e)}`);
}

// ---------- derived: the boxes on screen ----------

export function tauOf(s: AppState, model: string) {
  return s.taus[model] ?? s.models.find((m) => m.id === model)?.threshold ?? 0.5;
}

function applyReview(d: Run["detections"][number], r: Review | undefined, model: string): Box {
  return {
    id: d.id,
    t0: r?.t0 ?? d.t0,
    t1: r?.t1 ?? d.t1,
    f0: r?.f0 ?? d.f0,
    f1: r?.f1 ?? d.f1,
    score: d.score,
    label: r?.label ?? d.label,
    status: r?.status ?? "new",
    src: "model",
    model,
    note: r?.note ?? "",
    pair: false,
    below: false,
  };
}

function markPairs(sorted: Box[]) {
  // Sorted by t0, so a box can only overlap the ones that start before it ends.
  for (let i = 0; i < sorted.length; i++) {
    const a = sorted[i];
    for (let j = i + 1; j < sorted.length && sorted[j].t0 < a.t1; j++) {
      const b = sorted[j];
      if ((a.src === "ref") === (b.src === "ref")) continue;
      const overlap = Math.min(a.t1, b.t1) - Math.max(a.t0, b.t0);
      if (overlap > 0.3 * Math.min(a.t1 - a.t0, b.t1 - b.t0)) a.pair = b.pair = true;
    }
  }
}

let memo: { key: unknown[]; boxes: Box[] } = { key: [], boxes: [] };
/** Every visible box, sorted by start time. Memoised on the inputs it reads. */
export function boxesOf(s: AppState): Box[] {
  const key = [s.runs, s.ann, s.primary, s.hidden, s.taus, s.lay.marks, s.models];
  if (key.every((k, i) => k === memo.key[i])) return memo.boxes;
  const out: Box[] = [];
  for (const run of s.runs) {
    if (s.hidden[run.model]) continue;
    const tau = tauOf(s, run.model);
    const color = s.models.find((m) => m.id === run.model)?.color;
    if (run.model === s.primary) {
      for (const d of run.detections) {
        const b = applyReview(d, s.ann.reviews[d.id], run.model);
        b.below = b.status === "new" && b.score < tau;
        out.push(b);
      }
    } else {
      for (const d of run.detections) {
        if (d.score < tau || s.ann.reviews[d.id]?.status === "no") continue;
        out.push({ ...applyReview(d, undefined, run.model), src: "ref", color });
      }
    }
  }
  if (s.lay.marks)
    for (const m of s.ann.marks) out.push({ ...m, score: 0, status: "ok", src: "user", pair: false, below: false });
  out.sort((a, b) => a.t0 - b.t0);
  markPairs(out);
  memo = { key, boxes: out };
  return out;
}

/** What the filmstrip lists and J/K walk: everything except reference boxes the lead model has too. */
export function listedOf(s: AppState): Box[] {
  return boxesOf(s).filter(
    (b) =>
      !(b.src === "ref" && b.pair) &&
      (s.filter === "all" || (s.filter === "new" ? b.status === "new" : !b.pair && b.src !== "user")),
  );
}

/** A reference box's colour as the `--ref` CSS variable, for its card and status pill. */
export const refColor = (b: Box) =>
  b.src === "ref" && b.color ? ({ "--ref": b.color } as CSSProperties) : undefined;

/** Short model name for tight places: "Detector (variant)" -> "Detector". */
export const shortName = (m: Model) => m.name.replace(/\s*\(.*\)$/, "");

export const liveOf = (s: AppState) => listedOf(s).filter((b) => !b.below);
export const selected = (s: AppState) => (s.sel ? (boxesOf(s).find((b) => b.id === s.sel) ?? null) : null);

// ---------- opening audio ----------

async function loadSpec() {
  const { source, spec } = app();
  if (!source) return;
  const current = () => app().source?.sid === source.sid && app().spec === spec;
  // The picture starts as soon as the layout is known; the levels follow when their samples
  // (spread across the whole recording) are in, and replace the provisional exposure.
  const levels = api.levels(source.sid, spec);
  levels.catch(() => {}); // a failure is reported where it is awaited, below
  const meta = await api.meta(source.sid, spec);
  if (!current()) return;
  set({ meta, levels: null });
  const got = await levels;
  if (!current()) return;
  set({ levels: got });
  if (app().disp.auto) autoLevel();
}

/** Before the recording's levels are in: expose on the noise floor of what is on screen. */
export function provisionalLevel(floorDb: number | null) {
  const { levels, disp } = app();
  if (levels || !disp.auto || floorDb === null) return;
  const lo = Math.round(floorDb - 3);
  if (lo !== disp.loDb) set({ disp: { ...disp, loDb: lo, hiDb: lo + RANGE_DB } });
}

export function autoLevel() {
  const { levels, disp } = app();
  if (!levels) return;
  // Anchor on the noise floor, never on the loud end: the loud end tracks whatever ship went past.
  const lo = Math.round(levels.floor_db - 3);
  set({ disp: { ...disp, loDb: lo, hiDb: lo + RANGE_DB, auto: true } });
}

/** The open under way, until its recording is on screen: asking for another one drops it. Each
 *  open is its own object, so one dropped for another drops quietly even when the recording asked
 *  for next is the same one (`]` then `[`). */
let opening: { id: string } | null = null;

/** Closes the recording on the page (its review is saved first). */
function closeRec() {
  flushReview();
  set({
    source: null, meta: null, levels: null, runs: [], ann: { reviews: {}, marks: [] }, undo: [], sel: null,
    job: null, failed: {},
  });
}

/** Stops opening a recording (openRec drops it). */
function stopOpening() {
  opening = null;
  set({ busy: null });
}

/** Takes a recording off the list, closing it if it is open or being opened: another one being
 *  opened goes on. */
export function removeRec(id: string) {
  if (opening?.id === id) stopOpening();
  if (app().source?.sid === id) closeRec();
  remove(id);
}

/** Takes every recording off the list, after asking. */
export function clearRecs() {
  const n = recs().recs.length + recs().locked.reduce((k, l) => k + l.paths.length, 0);
  const ok = confirm(`Remove all ${n} recording${n === 1 ? "" : "s"} from the list? The audio this browser keeps is `
    + "deleted: downloads from NOAA's archive and the 2 kHz copies it holds of your recordings. Your folders are not "
    + "touched: the copies and tables in their narw-detector folders stay, for next time. Your reviews are kept, and "
    + "so are the scans: a recording added again opens with its detections, without a new scan.");
  if (!ok) return;
  stopOpening();
  closeRec();
  clearList();
}

/** Shows one of the recordings on the page. One the detector has not finished is scanned next,
 *  and its detections appear when the scan is done. */
export async function openRec(id: string) {
  if (opening?.id === id) return;
  const me = { id };
  opening = me;
  flushReview();
  const rec = recById(id);
  const name = rec?.path.slice(rec.path.lastIndexOf("/") + 1);
  reading.sid = id;
  reading.onProgress(0);
  set({ busy: rec?.file ? `Reading ${name}` : `Downloading ${name} from NOAA's archive` });
  try {
    const file = await fileOf(id);
    if (opening !== me) return;
    set({ busy: `Reading ${name}` });
    const source = await api.open(id, file).catch((e) => {
      // Its file was swapped for its 2 kHz copy while being read (recordings.reduce): read that.
      const now = recById(id)?.file;
      if (opening === me && now && now !== file) return api.open(id, now);
      throw e;
    });
    if (recById(id) === undefined || opening !== me) return;
    view.reset(source.duration, source.sr / 2);
    // Back where this recording was left, if it was open before.
    const was = prefs.views[source.url];
    if (was) {
      view.setTime(was[0], was[1], true);
      view.setFreq(was[2], was[3], true);
    }
    rememberView(source.url, was ?? viewRange());
    rememberOpen(id);
    void copyFromViewer(id, source.n_samples, () => api.audio(source.sid)).catch(() => {});
    set({
      source, meta: null, levels: null, runs: [], ann: { reviews: {}, marks: [] }, undo: [], sel: null,
      job: null, failed: {},
    });
    const [models, det, ann] = await Promise.all([
      api.models(),
      api.detections(source.sid),
      api.annotations(source.sid),
      loadSpec(),
    ]);
    if (app().source?.sid !== source.sid) return;
    const runs = det.runs;
    set({ models, runs, ann, primary: MODEL_ID, tab: app().tab === "call" ? "view" : app().tab });
    if (!runs.length) void runModel(MODEL_ID, true);
  } catch (e) {
    // One dropped for another (opening has moved on) is no error.
    if (opening === me) fail("Could not open that recording", e);
  } finally {
    if (opening === me) {
      opening = null;
      set({ busy: null });
    }
  }
}

// The model's threshold and availability arrive when it has loaded.
useRecs.subscribe((now, before) => {
  if (now.model !== before.model && app().source) void api.models().then((models) => set({ models }));
});

export async function setSpec(patch: { nfft?: number; overlap?: number; window?: SpecParams["window"]; pad?: number }) {
  const s = app();
  const nfft = patch.nfft ?? s.spec.nfft;
  const overlap = patch.overlap ?? s.overlap;
  const spec: SpecParams = {
    nfft, hop: hopOf(nfft, overlap), window: patch.window ?? s.spec.window, pad: patch.pad ?? s.spec.pad,
  };
  savePrefs({ nfft, overlap, window: spec.window, pad: spec.pad });
  set({ spec, overlap, meta: null });
  await loadSpec().catch((e) => fail("Could not compute the spectrogram", e));
}

export function setDisp(patch: Partial<AppState["disp"]>) {
  if (patch.cmap) savePrefs({ cmap: patch.cmap });
  set((s) => ({ disp: { ...s.disp, ...patch } }));
}
export const setLay = (patch: Partial<AppState["lay"]>) => set((s) => ({ lay: { ...s.lay, ...patch } }));
export function setPlayback(patch: Partial<Pick<AppState, "speed" | "louderDb" | "solo">>) {
  savePrefs({ playSpeed: patch.speed ?? app().speed, louderDb: patch.louderDb ?? app().louderDb });
  set(patch);
}

// ---------- models ----------

export async function runModel(model: string, quiet = false) {
  const { source, job } = app();
  if (!source || job) return;
  try {
    const { job: id } = await api.run(source.sid, model);
    const fresh: Run = { model, created: new Date().toISOString(), threshold: tauOf(app(), model), detections: [] };
    set((s) => ({
      job: { id, model, progress: 0 },
      runs: [...s.runs.filter((r) => r.model !== model), fresh],
      primary: s.primary ?? model,
      failed: { ...s.failed, [model]: "" },
    }));
    let cursor = 0;
    for (;;) {
      await new Promise((r) => setTimeout(r, 250));
      const st = await api.runState(id, cursor);
      if (app().source?.sid !== source.sid) return;
      cursor = st.cursor;
      set((s) => ({
        job: s.job && { ...s.job, progress: st.progress },
        runs: s.runs.map((r) =>
          r.model !== model
            ? r
            : {
                ...r,
                detections: st.detections.length ? [...r.detections, ...st.detections] : r.detections,
                trace:
                  st.trace_dt && st.trace?.length
                    ? { dt: st.trace_dt, values: [...(r.trace?.values ?? []), ...st.trace] }
                    : r.trace,
              },
        ),
      }));
      if (st.state === "error") throw new Error(st.error ?? "the model stopped");
      if (st.state === "done") break;
    }
    const n = app().runs.find((r) => r.model === model)?.detections.length ?? 0;
    if (!quiet) toast(`${n} detection${n === 1 ? "" : "s"}`);
  } catch (e) {
    if (!quiet) fail("The model run failed", e);
    else if (app().source?.sid === source.sid)
      set((s) => ({
        runs: s.runs.filter((r) => r.model !== model),
        failed: { ...s.failed, [model]: (e instanceof Error ? e.message : String(e)).replace(/^\w+Error: /, "") },
      }));
  } finally {
    if (app().source?.sid === source.sid) set({ job: null });
  }
}

export function setTau(model: string, tau: number) {
  set((s) => ({ taus: { ...s.taus, [model]: tau } }));
  if (model === MODEL_ID) setThreshold(tau);
  const b = selected(app());
  if (b?.below) set({ sel: null });
}

// ---------- review ----------

let saveTimer = 0;
function commit(ann: Annotations) {
  set((s) => ({ ann, undo: [...s.undo.slice(-80), s.ann] }));
  window.clearTimeout(saveTimer);
  saveTimer = window.setTimeout(saveNow, 500);
}
function saveNow() {
  saveTimer = 0;
  const { source, ann } = app();
  if (source) api.saveAnnotations(source.sid, ann).catch((e) => fail("Your review was not saved", e));
}

/** Writes the open recording's review now if a change is waiting (changes are written 0.5 s after
 *  the last one): before a table is made from it, another recording opens, or the page goes. */
export function flushReview() {
  if (!saveTimer) return;
  window.clearTimeout(saveTimer);
  saveNow();
}
addEventListener("beforeunload", flushReview);

export function undo() {
  const { undo: stack } = app();
  if (!stack.length) return toast("Nothing to undo");
  set({ ann: stack[stack.length - 1], undo: stack.slice(0, -1) });
  if (!selected(app())) set({ sel: null });
  window.clearTimeout(saveTimer);
  saveTimer = window.setTimeout(saveNow, 500);
  toast("Undone");
}

const withReview = (ann: Annotations, id: string, patch: Review): Annotations => ({
  ...ann,
  reviews: { ...ann.reviews, [id]: { ...ann.reviews[id], ...patch } },
});
const withMark = (ann: Annotations, id: string, patch: Partial<Mark>): Annotations => ({
  ...ann,
  marks: ann.marks.map((m) => (m.id === id ? { ...m, ...patch } : m)),
});

/** Change a box. Model detections are never rewritten: the change is stored as a review beside them. */
export function editBox(b: Box, patch: Partial<BoxGeom> & { label?: string; note?: string }) {
  const { ann } = app();
  if (b.src === "user") commit(withMark(ann, b.id, patch));
  else if (b.src === "model") commit(withReview(ann, b.id, patch));
}

/** Adds a label to the list and returns it; one already there (in any case) is returned as it is. */
export function addLabel(name: string) {
  const label = name.trim().replace(/\s+/g, " ");
  const had = app().labels.find((l) => l.toLowerCase() === label.toLowerCase());
  if (had || !label) return had;
  const labels = [...app().labels, label];
  savePrefs({ labels });
  set({ labels });
  return label;
}

/** Takes a label off the list. The boxes that have it keep it. */
export function removeLabel(label: string) {
  const labels = app().labels.filter((l) => l !== label);
  savePrefs({ labels });
  set({ labels });
}

const newId = () => `mark:${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;

export function addMark(g: BoxGeom, label = "upcall") {
  const mark: Mark = { id: newId(), ...g, label, note: "" };
  commit({ ...app().ann, marks: [...app().ann.marks, mark] });
  select(mark.id);
  return mark;
}

export function select(id: string | null, fly = false) {
  set((s) => ({ sel: id, tab: id ? "call" : s.tab }));
  const b = selected(app());
  if (b && fly) view.flyTo(b);
  view.dirty = true;
}

export function nextUnreviewed(after: Box | null = selected(app())) {
  const todo = liveOf(app()).filter((b) => b.status === "new");
  return todo.find((b) => !after || b.t0 > after.t0) ?? todo[0] ?? null;
}

/** Accept or reject the selection, then move on. Advancing happens before anything is redrawn. */
export function judge(status: "ok" | "no") {
  const s = app();
  const b = selected(s);
  if (!b) return toast("Select a detection first");
  set({ stamps: [...s.stamps.slice(-200), performance.now()] });
  if (b.src === "user") {
    if (status === "no") {
      commit({ ...s.ann, marks: s.ann.marks.filter((m) => m.id !== b.id) });
      set({ sel: null });
      toast("Mark removed");
    }
    return;
  }
  if (b.src === "ref") {
    // A reference model's box: adopt it as the reviewer's own mark, or dismiss it.
    const ann = withReview(s.ann, b.id, { status: "no" });
    if (status === "ok") {
      const mark: Mark = { id: newId(), t0: b.t0, t1: b.t1, f0: b.f0, f1: b.f1, label: b.label, note: "" };
      commit({ ...ann, marks: [...ann.marks, mark] });
      toast("Adopted as your mark");
    } else {
      commit(ann);
      toast("Dismissed");
    }
  } else {
    commit(withReview(s.ann, b.id, { status }));
  }
  const next = nextUnreviewed(b);
  const left = liveOf(app()).filter((x) => x.status === "new").length;
  select(next && next.id !== b.id ? next.id : null, true);
  if (b.src === "model") toast(`${status === "ok" ? "Accepted" : "Rejected"}${left ? ` · ${left} left` : " · all reviewed"}`);
}

export function bulkAccept(minScore: number) {
  const s = app();
  let ann = s.ann;
  let n = 0;
  for (const b of boxesOf(s))
    if (b.src === "model" && b.status === "new" && b.score >= minScore) {
      ann = withReview(ann, b.id, { status: "ok" });
      n++;
    }
  if (n) commit(ann);
  toast(`${n} accepted`);
}

export function step(dir: 1 | -1) {
  const s = app();
  const list = liveOf(s);
  if (!list.length) return;
  let i = s.sel ? list.findIndex((b) => b.id === s.sel) : -1;
  if (i < 0) {
    i = dir > 0 ? list.findIndex((b) => b.t0 > view.cursor) : list.map((b) => b.t0 < view.cursor).lastIndexOf(true);
    if (i < 0) i = dir > 0 ? 0 : list.length - 1;
  } else i = Math.min(list.length - 1, Math.max(0, i + dir));
  select(list[i].id, true);
}

// ---------- smart tools ----------

export async function growAt(t: number, f: number, rt?: number, rf?: number) {
  const { source, spec } = app();
  if (!source) return;
  const g = await api.grow(source.sid, spec, t, f, rt, rf).catch(() => null);
  if (!g) return toast("No clear call under the cursor");
  addMark(g);
  toast("Boxed from its energy");
}

export async function tighten() {
  const s = app();
  const b = selected(s);
  if (!b || !s.source) return toast("Select a box first");
  if (b.src === "ref") return toast("Adopt it first, then tighten");
  try {
    const m = await api.measure(s.source.sid, s.spec, b);
    const g = m.contour.length ? await api.grow(s.source.sid, s.spec, m.peak_t, m.peak_hz) : null;
    if (!g) return toast("No clear call inside the box");
    editBox(b, g);
    toast("Tightened to its energy");
  } catch (e) {
    fail("Could not tighten", e);
  }
}

// ---------- recordings ----------

const viewRange = (): [number, number, number, number] => [
  +view.target.t0.toFixed(3), +view.target.t1.toFixed(3), +view.target.f0.toFixed(1), +view.target.f1.toFixed(1),
];

/** Remember where the open recording is, for the next time it opens (called every few seconds). */
export function saveView() {
  const url = app().source?.url;
  const now = viewRange();
  const was = url ? prefs.views[url] : undefined;
  if (url && (!was || was.some((v, i) => v !== now[i]))) rememberView(url, now);
}

/** Opens the previous or next recording in the list (only those with calls, if it shows only
 *  those). */
export function stepRec(dir: 1 | -1) {
  const { recs: list, withCalls } = recs();
  // From the one being opened, if there is one: each step moves on from the last.
  const i = list.findIndex((r) => r.id === (opening?.id ?? app().source?.sid));
  let j = i < 0 && dir < 0 ? list.length : i;
  do j += dir; while (list[j] && !shown(list[j], withCalls, tauNow()));
  const next = list[j];
  if (!next) return toast(list.length > 1 ? "No more recordings that way" : "Add more recordings to step through them");
  void openRec(next.id);
}

export const ui = (patch: Partial<Pick<AppState, "tab" | "filter" | "gallery" | "palette" | "help" | "archive" | "report" | "primary">>) =>
  set(patch);
export const setHidden = (model: string, hidden: boolean) =>
  set((s) => ({ hidden: { ...s.hidden, [model]: hidden } }));
export const setPlaying = (playing: boolean) => set({ playing });
