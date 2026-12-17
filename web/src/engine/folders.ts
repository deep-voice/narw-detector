// Where recordings come from (a drop, a file dialog, a folder) and where their tables go back to.
// Chrome and Edge hand the page a handle on a folder the user chose or dropped (the File System
// Access API), so the tables can be written into it, in its narw-detector folder (copies.ts), with
// the 2 kHz copies. Firefox and Safari cannot write to the user's folders: there the tables come as
// a ZIP file, in the recordings' own layout.
import { dirIn, outDirs } from "./copies";
import { recs, tablesOf, type Entry, type Rec } from "./recordings";

export const canWriteFolders = typeof window.showDirectoryPicker === "function";

/** Every file under a folder, with its path from the folder's parent ("folder/sub/a.wav"). */
export async function filesOfFolder(root: FileSystemDirectoryHandle): Promise<Entry[]> {
  const out: Entry[] = [];
  async function walk(dir: FileSystemDirectoryHandle, path: string) {
    for await (const h of dir.values()) {
      if (h.kind === "file") out.push({ file: await (h as FileSystemFileHandle).getFile(), path: `${path}/${h.name}`, root });
      else await walk(h as FileSystemDirectoryHandle, `${path}/${h.name}`);
    }
  }
  await walk(root, root.name);
  return out.sort((a, b) => a.path.localeCompare(b.path));
}

/** The folder the user picks, or null if they close the dialog. The page asks to write into it
 *  too, for the copies and the tables. */
export async function chooseFolder() {
  try {
    return await window.showDirectoryPicker!({ id: "recordings", mode: "readwrite" });
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") return null;
    throw e;
  }
}

/** Every file under a dropped file or folder, with its path (the older entries API). */
async function entryFiles(entry: FileSystemEntry): Promise<Entry[]> {
  if (entry.isFile) {
    const file = await new Promise<File>((resolve, reject) => (entry as FileSystemFileEntry).file(resolve, reject));
    return [{ file, path: entry.fullPath.replace(/^\//, "") }];
  }
  const reader = (entry as FileSystemDirectoryEntry).createReader();
  const out: Entry[] = [];
  for (;;) {
    const batch = await new Promise<FileSystemEntry[]>((resolve, reject) => reader.readEntries(resolve, reject));
    if (!batch.length) return out;
    for (const e of batch) out.push(...(await entryFiles(e)));
  }
}

/** The files in a drop of files or folders. A dropped folder comes with its handle where the
 *  browser gives one, so its tables can be saved into it. */
export async function filesOfDrop(data: DataTransfer) {
  // Ask for everything now: the drop's data is gone once its event handler returns.
  const items = [...data.items].filter((i) => i.kind === "file").map((i) => ({
    entry: i.webkitGetAsEntry(), file: i.getAsFile(), handle: i.getAsFileSystemHandle?.() ?? Promise.resolve(null),
  }));
  const lists = await Promise.all(items.map(async ({ entry, file, handle }) => {
    const h = await handle;
    if (h?.kind === "directory") return filesOfFolder(h as FileSystemDirectoryHandle);
    return entry ? entryFiles(entry) : file ? [{ file, path: file.name }] : [];
  }));
  return lists.flat();
}

/** The recordings chosen in a file input (one file, several, or a folder). */
export const filesOfInput = (input: HTMLInputElement): Entry[] =>
  [...(input.files ?? [])].map((file) => ({ file, path: file.webkitRelativePath || file.name }));

// ---------------------------------------------------------------- saving into the folders

interface Table {
  rec: Rec;
  /** Its folder under the recording's root folder: narw-detector/ and the recording's subfolders. */
  dirs: string[];
  name: string;
  text: string;
}

/** The tables of the scanned recordings that came with a folder the browser can write into. */
function writableTables(reviewed: Map<string, string>): Table[] {
  return recs().recs.filter((r) => r.state === "done" && r.root).flatMap((r) =>
    tablesOf(r, reviewed.get(r.id)).map((t) => (
      { rec: r, dirs: outDirs(t.path), name: t.path.slice(t.path.lastIndexOf("/") + 1), text: t.text })));
}

/** The text of a file in a folder, or null if there is none. */
async function readIn(dir: FileSystemDirectoryHandle, name: string) {
  try {
    return await (await (await dir.getFileHandle(name)).getFile()).text();
  } catch (e) {
    if (e instanceof DOMException && e.name === "NotFoundError") return null;
    throw e;
  }
}

/** Writes the tables into the recordings' folders, in their narw-detector folders (outDirs). The
 *  browser asks for permission to edit each folder; a table already there that differs is
 *  replaced only if the user agrees. Resolves to the number of tables now in the folders, or null
 *  if the user said no. */
export async function saveToFolders(reviewed: Map<string, string>) {
  const tables = writableTables(reviewed);
  for (const root of new Set(tables.map((t) => t.rec.root!))) {
    if ((await root.requestPermission({ mode: "readwrite" })) !== "granted") return null;
  }
  const placed = await Promise.all(tables.map(async (t) => {
    const dir = await dirIn(t.rec.root!, t.dirs, false).catch(() => null);
    return { ...t, old: dir && (await readIn(dir, t.name)) };
  }));
  const differ = placed.filter((t) => t.old !== null && t.old !== t.text).length;
  const which = differ === 1 ? "1 table in the folder is different" : `${differ} tables in the folder are different`;
  if (differ && !confirm(`${which}. Replace ${differ === 1 ? "it" : "them"}?`)) {
    return null;
  }
  for (const t of placed.filter((p) => p.old !== p.text)) {
    const dir = await dirIn(t.rec.root!, t.dirs, true);
    const out = await (await dir.getFileHandle(t.name, { create: true })).createWritable();
    await out.write(t.text);
    await out.close();
  }
  return placed.length;
}
