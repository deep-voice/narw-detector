// Actions that need both the store and the stage, and the one list of commands that the keyboard,
// the command palette and the shortcut sheet all read.
import { api, reviewedTables } from "./engine/api";
import { canWriteFolders, chooseFolder, filesOfFolder, filesOfInput, saveToFolders } from "./engine/folders";
import type { ArchiveFile } from "./engine/noaa";
import { addArchived, addFiles, type Entry } from "./engine/recordings";
import { stop } from "./audio/player";
import { parseFileTime } from "./lib/geometry";
import { COLORMAPS } from "./lib/pixels";
import { stage, togglePlay } from "./stage/Stage";
import { view } from "./stage/view";
import {
  app,
  autoLevel,
  bulkAccept,
  flushReview,
  judge,
  nextUnreviewed,
  openRec,
  runModel,
  select,
  selected,
  setDisp,
  setHidden,
  setLay,
  setPlayback,
  step,
  stepRec,
  tighten,
  toast,
  ui,
  undo,
} from "./store";

export function verdict(status: "ok" | "no") {
  const id = app().sel;
  judge(status);
  if (id) stage()?.flash(id);
}

export function goNextUnreviewed() {
  const b = nextUnreviewed();
  if (b) select(b.id, true);
  else toast("Nothing left to review");
}

export function setSpeed(speed: number) {
  setPlayback({ speed });
  if (app().playing) {
    const t = stop();
    if (t !== null) view.cursor = t;
    togglePlay();
  }
}

export function toggleSolo() {
  const solo = !app().solo;
  setPlayback({ solo });
  toast(solo ? "Solo band on" : "Solo band off");
}

export function toggleFlat() {
  const flat = !app().disp.flat;
  setDisp({ flat });
  toast(flat ? "Noise flattened" : "Raw levels");
}

export function setBand(f0: number, f1: number) {
  view.setFreq(f0, f1);
}

/** Adds the recordings in the files or folder the user picks; opens the first if none is open.
 *  Where the browser can write into a folder, the folder comes through its own dialog. */
export async function pickFiles(folder = false) {
  if (folder && canWriteFolders) {
    try {
      const root = await chooseFolder();
      if (root) addRecordings(await filesOfFolder(root));
    } catch (e) {
      toast(`Could not read that folder. ${e instanceof Error ? e.message : e}`);
    }
    return;
  }
  const input = Object.assign(document.createElement("input"), { type: "file", multiple: true, accept: ".wav,.wave,.flac,.aif,.aiff,.aifc" });
  input.webkitdirectory = folder;
  input.onchange = () => addRecordings(filesOfInput(input));
  input.click();
}

/** Adds recordings from NOAA's archive; opens the first if none is open. */
export function addFromArchive(files: ArchiveFile[]) {
  const fresh = addArchived(files);
  ui({ archive: false });
  toast(`Added ${fresh.length} recording${fresh.length === 1 ? "" : "s"} from NOAA's archive`);
  if (!app().source && !app().busy) void openRec(fresh[0].id);
}

export function addRecordings(entries: Entry[]) {
  const fresh = addFiles(entries);
  if (!fresh.length) return toast("No WAV, FLAC or AIFF recordings there");
  if (!app().source && !app().busy) void openRec(fresh[0].id);
}

/** Writes every table into its recording's folder, in its narw-detector folder, in the folders
 *  the browser may write into. */
export async function saveTables() {
  flushReview();
  try {
    const n = await saveToFolders(reviewedTables());
    if (n !== null) toast(`Saved ${n} table${n === 1 ? "" : "s"} in the folder's narw-detector folder`);
  } catch (e) {
    toast(`Could not save. ${e instanceof Error ? e.message : e}`);
  }
}

/** Downloads the open recording's reviewed table. */
export async function exportRaven() {
  flushReview();
  const { source } = app();
  if (!source) return;
  try {
    const r = await api.exportRaven(source.sid);
    toast(`Downloaded ${r.rows} selection${r.rows === 1 ? "" : "s"}`);
  } catch (e) {
    toast(`Download failed. ${e instanceof Error ? e.message : e}`);
  }
}

export interface Command {
  name: string;
  key?: string;
  run: () => void;
}

export function commands(): Command[] {
  const s = app();
  return [
    { name: "Add recordings", key: "O", run: () => pickFiles() },
    { name: "Add a folder of recordings", run: () => pickFiles(true) },
    { name: "Add recordings from NOAA's archive", run: () => ui({ archive: true }) },
    { name: "Next recording", key: "]", run: () => stepRec(1) },
    { name: "Previous recording", key: "[", run: () => stepRec(-1) },
    ...s.models.filter((m) => m.available).map((m) => ({ name: `Run ${m.name} on this recording again`, run: () => void runModel(m.id) })),
    ...s.runs.map((r) => {
      const name = s.models.find((m) => m.id === r.model)?.name ?? r.model;
      return { name: `${s.hidden[r.model] ? "Show" : "Hide"} ${name} boxes`, run: () => setHidden(r.model, !s.hidden[r.model]) };
    }),
    { name: "Next unreviewed detection", key: "N", run: goNextUnreviewed },
    { name: "Accept every detection scoring 0.90 or higher", run: () => bulkAccept(0.9) },
    { name: "Open the contact sheet", key: "G", run: () => ui({ gallery: !app().gallery }) },
    { name: "Zoom to fit the whole recording", key: "F", run: () => view.fit() },
    { name: "Reset the frequency axis to 0–1 kHz", run: () => view.fitFreq() },
    { name: "Zoom to the selection", key: "Z", run: () => { const b = selected(app()); if (b) view.flyTo(b); } },
    { name: "Auto level", key: "L", run: autoLevel },
    { name: "Flatten noise", key: "D", run: toggleFlat },
    { name: "Tighten the selection to its energy", key: "T", run: () => void tighten() },
    { name: "Solo the selected band on playback", key: "S", run: toggleSolo },
    { name: "Band: upcall, 50–350 Hz", run: () => setBand(50, 350) },
    { name: "Band: full", run: () => setBand(0, view.nyquist) },
    ...Object.keys(COLORMAPS).map((c) => ({ name: `Colormap: ${c}`, run: () => setDisp({ cmap: c }) })),
    ...[1, 2, 4, 8].map((v) => ({ name: `Playback speed ${v}×`, run: () => setSpeed(v) })),
    { name: "Toggle the waveform", run: () => setLay({ wave: !app().lay.wave }) },
    { name: "Toggle the spectrum slice", run: () => setLay({ slice: !app().lay.slice }) },
    { name: "Download the reviewed Raven table", run: () => void exportRaven() },
    { name: "Undo", key: "⌘Z", run: undo },
    { name: "Keyboard shortcuts", key: "?", run: () => ui({ help: true }) },
    { name: "Report a bug", run: () => ui({ report: true }) },
  ];
}

/** Keys that are not tied to a command row. */
export const KEY_HELP: [string, string][] = [
  ["J / K", "Fly to the next or previous detection"],
  ["N", "Next unreviewed"],
  ["A / X", "Accept or reject, then advance"],
  ["1 – 8", "Label the selection"],
  ["Space", "Play the selection, or from the cursor"],
  ["Drag", "Mark a call the model missed"],
  ["Double-click", "Box a call from its energy"],
  ["Drag an edge", "Fix a detection's time or band"],
  ["T", "Tighten the selection to its energy"],
  ["Scroll", "Zoom at the cursor; sideways to pan"],
  ["Scroll on the Hz axis", "Zoom frequency (or Shift + scroll anywhere)"],
  ["Drag the Hz axis", "Pan frequency; double-click it to reset"],
  ["↑ / ↓", "Zoom frequency in or out"],
  ["Alt + drag", "Pan"],
  ["Z / F", "Zoom to the selection, or fit"],
  ["D", "Flatten noise"],
  ["S", "Solo the selected band on playback"],
  ["G", "Contact sheet"],
  ["O", "Add recordings"],
  ["[ / ]", "Previous or next recording"],
  ["⌘Z", "Undo"],
  ["⌘K", "Search actions"],
];

/** "Dec 8 · 21:00" for a file whose name carries a timestamp, else the name. */
export function fileWhen(name: string) {
  const d = parseFileTime(name);
  if (!d) return null;
  return {
    date: d,
    day: d.toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" }),
    time: `${String(d.getUTCHours()).padStart(2, "0")}:${String(d.getUTCMinutes()).padStart(2, "0")}`,
  };
}

export { step, togglePlay };
