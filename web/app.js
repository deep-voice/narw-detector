// The web app's page: collects recordings, sends them to the worker one at a time, and offers
// each table for download, one by one or all in a ZIP.
import { zipBlob } from "./zip.js";

const $ = (id) => document.getElementById(id);
const RECORDING = /\.(wave?|flac)$/i;
const OTHER_AUDIO = /\.(aiff?|mp3|ogg|m4a|sud)$/i;

const worker = new Worker("worker.js", { type: "module" });
const rows = [];
let modelReady = false;
let running = null;

/** "deployment/a.wav" -> "deployment/a.selections.txt" (narw-detect's naming). */
function tableName(path) {
  return path.replace(/\.[^./]*$/, "") + ".selections.txt";
}

function addRow(file, path) {
  const li = document.createElement("li");
  const name = Object.assign(document.createElement("span"), { className: "name", textContent: path });
  const bar = Object.assign(document.createElement("progress"), { max: 1, value: 0 });
  const result = Object.assign(document.createElement("span"), { className: "result muted",
                                                                 textContent: "Waiting" });
  li.append(name, bar, result);
  $("recordings").append(li);
  rows.push({ id: rows.length, file, path, bar, result, state: "waiting", table: null });
}

function addFiles(entries) {
  const recordings = entries.filter((e) => RECORDING.test(e.file.name));
  const other = entries.filter((e) => OTHER_AUDIO.test(e.file.name)).length;
  for (const { file, path } of recordings) addRow(file, path);
  const skipped = $("skipped");
  skipped.hidden = other === 0;
  skipped.textContent = `Skipped ${other} audio file(s) that are not WAV or FLAC. To use them, ` +
    "convert them to WAV, or run the narw-detect command-line tool.";
  next();
}

function next() {
  if (running || !modelReady) return;
  running = rows.find((r) => r.state === "waiting") ?? null;
  if (!running) return;
  running.state = "running";
  running.result.textContent = "Finding upcalls…";
  worker.postMessage({ id: running.id, file: running.file });
}

function finish(row, calls, table) {
  row.state = "done";
  row.table = table;
  row.bar.value = 1;
  const url = URL.createObjectURL(new Blob([table], { type: "text/plain" }));
  const link = Object.assign(document.createElement("a"), {
    href: url, download: tableName(row.file.name), textContent: "Download table" });
  row.result.className = "result";
  row.result.replaceChildren(`${calls} upcall${calls === 1 ? "" : "s"}`, link);
  $("download-all").disabled = false;
}

function fail(row, message) {
  row.state = "failed";
  row.result.className = "result error";
  row.result.textContent = `Could not be read: ${message}`;
}

worker.onmessage = ({ data }) => {
  if (data.type === "ready") {
    modelReady = true;
    $("model-status").textContent = `Model loaded. Detection threshold ${data.tau.toFixed(4)}.`;
    next();
    return;
  }
  if (data.type === "failed") {
    $("model-status").textContent = `The model could not be loaded: ${data.message}`;
    $("model-status").className = "error";
    return;
  }
  const row = rows[data.id];
  if (data.type === "progress") {
    row.bar.value = data.done / data.total;
    return;
  }
  if (data.type === "done") finish(row, data.calls, data.table);
  else fail(row, data.message);
  running = null;
  next();
};

/** Every file under a dropped file or folder, with its path. */
async function entryFiles(entry) {
  if (entry.isFile) {
    const file = await new Promise((resolve, reject) => entry.file(resolve, reject));
    return [{ file, path: entry.fullPath.replace(/^\//, "") }];
  }
  const reader = entry.createReader();
  const out = [];
  for (;;) {
    const batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
    if (!batch.length) return out;
    for (const e of batch) out.push(...await entryFiles(e));
  }
}

const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", async (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  const entries = [...e.dataTransfer.items].map((item) => item.webkitGetAsEntry()).filter(Boolean);
  addFiles((await Promise.all(entries.map(entryFiles))).flat());
});

$("pick-files").addEventListener("click", () => $("files").click());
$("pick-folder").addEventListener("click", () => $("folder").click());
for (const input of [$("files"), $("folder")]) {
  input.addEventListener("change", () => {
    addFiles([...input.files].map((file) => ({ file, path: file.webkitRelativePath || file.name })));
    input.value = "";
  });
}

$("download-all").addEventListener("click", () => {
  const seen = new Map();
  const files = rows.filter((r) => r.state === "done").map((r) => {
    let name = tableName(r.path);
    const n = (seen.get(name) ?? 0) + 1;
    seen.set(name, n);
    if (n > 1) name = name.replace(/\.selections\.txt$/, ` (${n}).selections.txt`);
    return { name, text: r.table };
  });
  const link = Object.assign(document.createElement("a"), {
    href: URL.createObjectURL(zipBlob(files)), download: "narw_upcall_tables.zip" });
  link.click();
});

window.addEventListener("beforeunload", (e) => {
  if (running || rows.some((r) => r.state === "waiting")) e.preventDefault();
});
