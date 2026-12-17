// The list of recordings, put back when the page is reloaded or opened again. recordings.ts saves
// it as it changes (scans.ts keeps it); this puts it back.
import { askToOpen } from "./copies";
import { filesOfFolder } from "./folders";
import { keepOnly } from "./noaa";
import { addFiles, fileKey, restoreList, useRecs, type Entry, type Locked, type Rec } from "./recordings";
import { loadSession } from "./scans";

const byPath = (entries: Entry[]) => new Map(entries.map((e) => [e.path, e]));

/** Puts the list back as it was. Recordings from a folder the browser may no longer read wait
 *  until the user allows it again (unlock). Resolves to the recording that was open, if it is
 *  back, and when its scan is back: opened before, it would be scanned again. */
export async function restoreSession() {
  const s = await loadSession().catch(() => undefined);
  if (!s?.recs.length) {
    void keepOnly(new Set());
    return undefined;
  }
  const folders = await Promise.all(s.roots.map(async (root) =>
    (await root.queryPermission({ mode: "read" })) === "granted" ? byPath(await filesOfFolder(root)) : null));
  const items: Omit<Rec, "id">[] = [];
  const locked = new Map<number, string[]>();
  for (const r of s.recs) {
    if ("archived" in r) {
      items.push({ path: r.archived.name, archived: r.archived, chunk: r.chunk, state: "waiting", progress: 0 });
    } else if (folders[r.root]) {
      const entry = folders[r.root]!.get(r.path);
      if (entry) items.push({ ...entry, state: "waiting", progress: 0 });
    } else {
      locked.set(r.root, [...(locked.get(r.root) ?? []), r.path]);
    }
  }
  const asked: Locked[] = [...locked].map(([i, paths]) => ({ root: s.roots[i], paths }));
  const { fresh, scans } = await restoreList(items, s.chunk, asked, s.copies ?? [], s.open);
  return { open: fresh.find((r) => fileKey(r) === s.open)?.id, scans };
}

/** Asks the browser to read a folder again, and to write into it for the copies (on a click: it
 *  needs one), and puts its recordings back at the end of the list. */
export async function unlock(i: number) {
  const { root, paths } = useRecs.getState().locked[i];
  if (!(await askToOpen(root))) return;
  const entries = byPath(await filesOfFolder(root));
  useRecs.setState((s) => ({ locked: s.locked.filter((l) => l.root !== root) }));
  addFiles(paths.flatMap((p) => entries.get(p) ?? []));
}
