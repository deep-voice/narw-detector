// NOAA's passive acoustic archive: its folders, and the recordings in one folder to add to the
// list. Each recording is downloaded when its turn to be scanned comes (engine/recordings.ts).
import { useEffect, useRef, useState } from "react";
import { addFromArchive } from "../actions";
import { ARCHIVE_URL, folderOf, list, type ArchiveFile, type Listing } from "../engine/noaa";
import { RECORDING } from "../lib/formats";
import { ui, useApp } from "../store";
import { fmtSize } from "./Recordings";

/** Right whales are mostly in the Northeast Fisheries Science Center's recordings. */
const START = "nefsc/audio/";

const parentOf = (folder: string) => folder.replace(/[^/]+\/$/, "");
const lastPart = (name: string) => name.replace(/\/$/, "").split("/").pop();

export function Archive() {
  const open = useApp((s) => s.archive);
  return open ? <ArchiveSheet /> : null;
}

function ArchiveSheet() {
  const [folder, setFolder] = useState(() => localStorage.getItem("narw-archive") ?? START);
  const [typed, setTyped] = useState("");
  const [listing, setListing] = useState<Listing | null>(null);
  const [error, setError] = useState("");
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [listingAll, setListingAll] = useState(false);
  /** The folder on screen, so a listing that comes back after the user moved on is dropped. */
  const shown = useRef(folder);

  useEffect(() => {
    let live = true;
    shown.current = folder;
    setListingAll(false);
    setTyped(ARCHIVE_URL + folder);
    setListing(null);
    setError("");
    setPicked(new Set());
    list(folder).then(
      (l) => { if (live) { setListing(l); localStorage.setItem("narw-archive", folder); } },
      (e) => live && setError(`Could not list this folder. ${e instanceof Error ? e.message : e}`),
    );
    return () => { live = false; };
  }, [folder]);

  const more = async () => {
    try {
      const page = await list(folder, listing!.next);
      setListing((l) => l && { folders: [...l.folders, ...page.folders], files: [...l.files, ...page.files], next: page.next });
    } catch (e) {
      setError(`Could not list more. ${e instanceof Error ? e.message : e}`);
    }
  };

  /** Lists the rest of the folder's pages, then ticks every recording in it. */
  const wholeFolder = async () => {
    const at = folder;
    setListingAll(true);
    try {
      let l = listing!;
      while (l.next) {
        const page = await list(at, l.next);
        l = { folders: [...l.folders, ...page.folders], files: [...l.files, ...page.files], next: page.next };
      }
      if (shown.current !== at) return;
      setListing(l);
      setPicked(new Set(l.files.filter((f) => RECORDING.test(f.name)).map((f) => f.name)));
    } catch (e) {
      if (shown.current === at) setError(`Could not list the whole folder. ${e instanceof Error ? e.message : e}`);
    } finally {
      if (shown.current === at) setListingAll(false);
    }
  };

  const recordings: ArchiveFile[] = listing?.files.filter((f) => RECORDING.test(f.name)) ?? [];
  const others = (listing?.files.length ?? 0) - recordings.length;
  const chosen = recordings.filter((f) => picked.has(f.name));
  const bytes = chosen.reduce((n, f) => n + f.size, 0);
  const all = recordings.length > 0 && chosen.length === recordings.length && !listing?.next;
  const toggle = (name: string) => setPicked((p) => {
    const q = new Set(p);
    if (!q.delete(name)) q.add(name);
    return q;
  });
  const close = () => ui({ archive: false });

  return (
    <div className="veil" onClick={(e) => e.target === e.currentTarget && close()}>
      <div className="sheet arch">
        <div className="apath">
          <button className="ib" aria-label="Up one folder" title="Up one folder" disabled={!folder}
            onClick={() => setFolder(parentOf(folder))}>
            <svg viewBox="0 0 16 16" className="line"><path d="M8 13V3.5M4 7.5 8 3.5l4 4" /></svg>
          </button>
          <input value={typed} aria-label="Folder in NOAA's archive" spellCheck={false}
            onChange={(e) => setTyped(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") setFolder(folderOf(typed));
              else if (e.key === "Escape") close();
            }} />
        </div>
        <ul>
          {error && <li className="bad">{error}</li>}
          {!listing && !error && <li>Loading</li>}
          {listing?.folders.map((f) => (
            <li key={f} onClick={() => setFolder(f)}>
              <span className="aname">
                <svg viewBox="0 0 16 16" className="line"><path d="M1.5 4.5v8h13v-6.5h-6l-1.5-1.5z" /></svg>
                {lastPart(f)}
              </span>
            </li>
          ))}
          {recordings.map((f) => (
            <li key={f.name} className={picked.has(f.name) ? "on" : ""} onClick={() => toggle(f.name)}>
              <span className="aname"><input type="checkbox" readOnly checked={picked.has(f.name)} tabIndex={-1} />{lastPart(f.name)}</span>
              <span className="num">{fmtSize(f.size)}</span>
            </li>
          ))}
          {listing?.next && <li className="amore" onClick={() => void more()}>Show more</li>}
          {listing && !listing.folders.length && !recordings.length && <li>No recordings here</li>}
          {others > 0 && <li className="aother">{others} other file{others === 1 ? "" : "s"}, not recordings</li>}
        </ul>
        <div className="afoot">
          <button className="btn" disabled={!recordings.length || listingAll}
            onClick={() => (all ? setPicked(new Set()) : void wholeFolder())}>
            {listingAll ? "Listing the folder" : all ? "Select none" : "Select the whole folder"}
          </button>
          <span className="note">Downloaded when scanned</span>
          <button className="btn primary" disabled={!chosen.length} onClick={() => addFromArchive(chosen)}>
            Add {chosen.length ? chosen.length.toLocaleString("en-US") : ""} recording{chosen.length === 1 ? "" : "s"}{chosen.length ? ` · ${fmtSize(bytes)}` : ""}
          </button>
        </div>
      </div>
    </div>
  );
}
