// The 2 kHz copies of recordings from the computer, which the viewer reads instead of decoding the
// original again (recordings.keepLocalCopy). A recording from a folder the page may write into
// keeps its copy in that folder, under narw-detector/, beside the tables saved there: the next
// time the folder is opened, in any browser, the copy is there. The others keep theirs in the
// browser's storage for the page (noaa.keepCopy). The recordings themselves are never touched.

/** The folder, inside a folder of recordings, that holds what the app writes there. */
export const OUT_DIR = "narw-detector";

/** The INFO comment that names the original a copy was made from, by its key (recordings.fileKey:
 *  name, size and date): a copy is used only for that file. */
const NOTE = "narw-detector 2 kHz copy of ";

const text = (view: DataView, at: number, s: string) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
const fourcc = (view: DataView, at: number) => String.fromCharCode(...[0, 1, 2, 3].map((i) => view.getUint8(at + i)));

/** A mono 16-bit WAV file at 2 kHz of x (values outside ±1 are clipped), with the key of the
 *  original it copies in an INFO comment. Half the size of the detector's 32-bit samples, and
 *  16 bits hold these recordings' level range. */
export function wav16(x: Float32Array, key: string) {
  const note = new TextEncoder().encode(`${NOTE}${key}\0`);
  const icmt = note.length + (note.length % 2);
  const list = 4 + 8 + icmt;
  const head = new DataView(new ArrayBuffer(12 + 24 + 8 + list + 8));
  text(head, 0, "RIFF");
  head.setUint32(4, head.byteLength - 8 + 2 * x.length, true);
  text(head, 8, "WAVEfmt ");
  head.setUint32(16, 16, true);
  head.setUint16(20, 1, true); // PCM
  head.setUint16(22, 1, true);
  head.setUint32(24, 2000, true);
  head.setUint32(28, 2000 * 2, true);
  head.setUint16(32, 2, true);
  head.setUint16(34, 16, true);
  text(head, 36, "LIST");
  head.setUint32(40, list, true);
  text(head, 44, "INFOICMT");
  head.setUint32(52, note.length, true);
  new Uint8Array(head.buffer, 56, note.length).set(note);
  text(head, 56 + icmt, "data");
  head.setUint32(60 + icmt, 2 * x.length, true);
  const pcm = new Int16Array(x.length);
  for (let i = 0; i < x.length; i++) pcm[i] = Math.max(-32768, Math.min(32767, Math.round(x[i] * 32768)));
  return new Blob([head, pcm], { type: "audio/wav" });
}

/** The key of the original a copy (wav16) was made from, or null for any other file. */
export async function copyOf(blob: Blob) {
  const head = new DataView(await blob.slice(0, 2048).arrayBuffer());
  for (let at = 12; at + 8 <= head.byteLength;) {
    const id = fourcc(head, at);
    const size = head.getUint32(at + 4, true);
    if (id === "data") return null;
    if (id === "LIST" && at + 12 <= head.byteLength && fourcc(head, at + 8) === "INFO") {
      for (let s = at + 12; s + 8 <= Math.min(at + 8 + size, head.byteLength);) {
        const n = head.getUint32(s + 4, true);
        if (fourcc(head, s) === "ICMT" && s + 8 + n <= head.byteLength) {
          const note = new TextDecoder().decode(new Uint8Array(head.buffer, s + 8, n)).replace(/\0+$/, "");
          return note.startsWith(NOTE) ? note.slice(NOTE.length) : null;
        }
        s += 8 + n + (n % 2);
      }
    }
    at += 8 + size + (size % 2);
  }
  return null;
}

/** Where a recording's copy and tables go in its folder, from its path ("root/sub/a.flac"):
 *  narw-detector/ and the recording's subfolders, so same-named recordings stay apart. */
export const outDirs = (path: string) => [OUT_DIR, ...path.split("/").slice(1, -1)];

/** "root/sub/a.flac" -> "a.2k.wav". */
export const copyFileName = (path: string) => path.slice(path.lastIndexOf("/") + 1).replace(/\.[^.]*$/, "") + ".2k.wav";

/** Whether a path ("root/sub/a.wav") is in a narw-detector folder: the app's own files. */
export const isOurs = (path: string) => path.split("/").slice(0, -1).includes(OUT_DIR);

/** The folder at `dirs` under `root`, made if `create`. */
export async function dirIn(root: FileSystemDirectoryHandle, dirs: string[], create: boolean) {
  let dir = root;
  for (const d of dirs) dir = await dir.getDirectoryHandle(d, { create });
  return dir;
}

/** The copy in its folder of the recording at `path` under `root`, if it is the copy of this file
 *  (`key`). */
export async function folderCopy(root: FileSystemDirectoryHandle, path: string, key: string) {
  try {
    const file = await (await (await dirIn(root, outDirs(path), false)).getFileHandle(copyFileName(path))).getFile();
    return (await copyOf(file)) === key ? file : null;
  } catch {
    return null;
  }
}

/** Writes the copy (wav16) of the recording at `path` under `root` into its folder. */
export async function toFolder(root: FileSystemDirectoryHandle, path: string, wav: Blob) {
  const handle = await (await dirIn(root, outDirs(path), true)).getFileHandle(copyFileName(path), { create: true });
  const out = await handle.createWritable();
  await out.write(wav);
  await out.close();
  return handle.getFile();
}

// ---------------------------------------------------------------- permission to write

/** Whether the page may write into a folder now. */
export const canWrite = async (root: FileSystemDirectoryHandle) =>
  (await root.queryPermission({ mode: "readwrite" })) === "granted";

/** Folders whose write permission was refused here: not asked again until a reload. */
const refused = new Set<FileSystemDirectoryHandle>();
/** Folders to ask about at the next click: a drop or a reload cannot ask, only a click can. */
const toAsk = new Set<FileSystemDirectoryHandle>();

function askNow() {
  for (const root of toAsk) {
    void root.requestPermission({ mode: "readwrite" }).then((p) => p !== "granted" && refused.add(root), () => {});
  }
  toAsk.clear();
}

/** Asks, at the next click, to write into a folder of recordings that the page may only read: its
 *  copies go into it then, and in the browser's storage meanwhile or if the user says no. */
export async function askToWrite(root: FileSystemDirectoryHandle) {
  if (refused.has(root) || toAsk.has(root) || (await canWrite(root))) return;
  toAsk.add(root);
  addEventListener("click", askNow, { capture: true, once: true });
}

/** Asks, on a click, to read a folder again and to write into it; if writing is refused, to read
 *  it only. Resolves to whether the page may read it. */
export async function askToOpen(root: FileSystemDirectoryHandle) {
  if (!refused.has(root)) {
    if ((await root.requestPermission({ mode: "readwrite" }).catch(() => "denied")) === "granted") return true;
    refused.add(root);
  }
  return (await root.requestPermission({ mode: "read" }).catch(() => "denied")) === "granted";
}
