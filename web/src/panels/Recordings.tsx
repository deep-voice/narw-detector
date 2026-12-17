// The recordings on the page: the detector's queue, what it found in each, and the tables.
import { memo, useEffect, useRef } from "react";
import { pickFiles, saveTables } from "../actions";
import { fmtTime } from "../lib/geometry";
import { reviewedTables } from "../engine/api";
import {
  callsOf, downloadAll, downloadTable, reviewChunk, setRaven, setWithCalls, shown, tableName, tauNow, useRecs,
  type Rec,
} from "../engine/recordings";
import { unlock } from "../engine/session";
import { clearRecs, flushReview, openRec, removeRec, ui, useApp } from "../store";

/** 405 MB, 1.2 GB. */
export const fmtSize = (bytes: number) =>
  bytes < 1e9 ? `${Math.max(1, Math.round(bytes / 1e6))} MB` : `${(bytes / 1e9).toFixed(1)} GB`;

const threads = () => (self.crossOriginIsolated ? "multi-threaded" : "one thread");

export function ModelStatus() {
  const model = useRecs((s) => s.model);
  const error = useRecs((s) => s.modelError);
  if (model === "failed") return <div className="mstat bad" title={error}><i />The model could not load. {error}</div>;
  if (model === "loading") return <div className="mstat"><span className="spin" />Loading the model</div>;
  return <div className="mstat ok" title={`Runs in this tab, ${threads()}`}><i />Model ready</div>;
}

function Status({ rec }: { rec: Rec }) {
  const tau = useRecs(tauNow);
  if (rec.state === "failed") return <span className="rs bad" title={rec.error}>{rec.error}</span>;
  if (rec.state === "waiting") {
    if (rec.archived && rec.file) return <span className="rs">Downloaded, waiting</span>;
    return <span className="rs">Waiting{rec.archived && <span className="num"> · {fmtSize(rec.archived.size)}</span>}</span>;
  }
  if (rec.state === "scanning" || rec.state === "downloading") {
    const down = rec.state === "downloading";
    return (
      <span className="rs" title={down ? "Downloading from NOAA's archive" : undefined}>
        <span className={`rbar${down ? " down" : ""}`}><i style={{ width: `${rec.progress * 100}%` }} /></span>
        <span className="num">{down ? "↓ " : ""}{Math.round(rec.progress * 100)}%</span>
      </span>
    );
  }
  const calls = callsOf(rec, tau);
  return (
    <span className="rs">
      <b className={`num${calls ? " hit" : ""}`}>{calls}</b> call{calls === 1 ? "" : "s"}
      <span className="num"> · {fmtTime(rec.duration ?? 0, 0)}</span>
    </span>
  );
}

/** One recording. Memoized: a whole NOAA folder is thousands of rows, and a download's progress
 *  must not redraw them all. */
const Row = memo(function Row({ rec, open }: { rec: Rec; open: boolean }) {
  useRecs((s) => s.raven);
  const slash = rec.path.lastIndexOf("/");
  return (
    <div className={`rrow${open ? " on" : ""}`}>
      <button className="rmain" onClick={() => void openRec(rec.id)} title={rec.path}>
        <span className="rname">
          {/* Cut from the left (the name's end matters most), but read left to right. */}
          <bdi dir="ltr">
            {slash >= 0 && <span className="rdir">{rec.path.slice(0, slash + 1)}</span>}
            {rec.path.slice(slash + 1)}
          </bdi>
        </span>
        <Status rec={rec} />
      </button>
      {rec.state === "done" && (
        <button className="ib" title={`Download ${tableName(rec.path)}`} aria-label="Download its table"
          onClick={() => downloadTable(rec)}>
          <svg viewBox="0 0 16 16" className="line"><path d="M8 2.5v8M4.5 7 8 10.5 11.5 7M3 13.5h10" /></svg>
        </button>
      )}
      {rec.state !== "scanning" && (
        <button className="ib" title="Remove from the list (its review is kept)" aria-label="Remove" onClick={() => removeRec(rec.id)}>
          <svg viewBox="0 0 16 16" className="line"><path d="M4.5 4.5l7 7M11.5 4.5l-7 7" /></svg>
        </button>
      )}
    </div>
  );
});

interface ChunkStats { n: number; bytes: number; scanned: number }

/** Each chunk of NOAA's archive in the list: its recordings, their size, how many are scanned. */
function chunkStats(recs: Rec[]) {
  const stats = new Map<number, ChunkStats>();
  for (const r of recs) {
    if (r.chunk === undefined) continue;
    const s = stats.get(r.chunk) ?? { n: 0, bytes: 0, scanned: 0 };
    s.n++;
    s.bytes += r.archived!.size;
    if (r.state === "done" || r.state === "failed") s.scanned++;
    stats.set(r.chunk, s);
  }
  return stats;
}

/** Where a chunk stands, beside the one under review. */
function chunkState(c: number, s: ChunkStats, current: number) {
  if (c < current) return "audio deleted";
  if (c > current + 1) return "waits";
  const scanning = s.scanned < s.n ? `${s.scanned} of ${s.n} scanned` : "scanned";
  return c === current ? `under review · ${scanning}` : `scanned ahead · ${scanning}`;
}

function ChunkHead({ c, s, current }: { c: number; s: ChunkStats; current: number }) {
  return (
    <div className={`rchunk${c === current ? " on" : ""}`}>
      <b>Chunk {c}</b> <span className="num">{s.n} · {fmtSize(s.bytes)}</span> <i>{chunkState(c, s, current)}</i>
    </div>
  );
}

/** Folders whose recordings were in the list before a reload: the browser asks to read them again. */
function LockedFolders() {
  const locked = useRecs((s) => s.locked);
  return locked.map((l, i) => (
    <div className="rlock" key={l.root.name + i}>
      <span><b className="num">{l.paths.length}</b> recording{l.paths.length === 1 ? "" : "s"} in <bdi>{l.root.name}</bdi></span>
      <button className="btn" onClick={() => void unlock(i)} title="The browser asks again before the page may read this folder">
        Open again
      </button>
    </div>
  ));
}

export function Recordings() {
  const recs = useRecs((s) => s.recs);
  const withCalls = useRecs((s) => s.withCalls);
  const tau = useRecs(tauNow);
  const rows = recs.filter((r) => shown(r, withCalls, tau));
  const current = useRecs((s) => s.chunk);
  const stats = chunkStats(recs);
  const last = Math.max(0, ...stats.keys());
  const list = useRef<HTMLDivElement>(null);
  // Moving on to a chunk brings it into view.
  useEffect(() => {
    list.current?.querySelector(".rchunk.on")?.scrollIntoView({ block: "start", behavior: "smooth" });
  }, [current]);
  const skipped = useRecs((s) => s.skipped);
  const openId = useApp((s) => s.source?.sid);
  const done = recs.filter((r) => r.state === "done");
  const calls = done.reduce((n, r) => n + callsOf(r, tau), 0);
  const savable = done.some((r) => r.root);
  const raven = useRecs((s) => s.raven);
  return (
    <aside className="recs">
      <div className="rhead">
        <h3>Recordings <span className="num">{withCalls ? `${rows.length} of ${recs.length}` : recs.length}</span></h3>
      </div>
      <div className="seg rfilt" title="List only the recordings with calls; [ and ] step through those">
        <button className={withCalls ? "" : "on"} onClick={() => setWithCalls(false)}>All</button>
        <button className={withCalls ? "on" : ""} onClick={() => setWithCalls(true)}>With calls</button>
      </div>
      <ModelStatus />
      <div className="rlist" ref={list}>
        <LockedFolders />
        {withCalls && !rows.length && recs.length > 0 && <div className="note rskip">No recording with calls yet</div>}
        {rows.map((r, i) => (r.chunk !== undefined && r.chunk !== rows[i - 1]?.chunk ? [
          <ChunkHead key={`chunk${r.chunk}`} c={r.chunk} s={stats.get(r.chunk)!} current={current} />,
          <Row key={r.id} rec={r} open={r.id === openId} />,
        ] : <Row key={r.id} rec={r} open={r.id === openId} />))}
        {skipped > 0 && <div className="note rskip">{skipped} other audio file{skipped === 1 ? "" : "s"} skipped (not WAV, FLAC or AIFF)</div>}
        <div className="radd">
          <button className="btn" onClick={() => pickFiles()}>
            <svg viewBox="0 0 16 16" className="line"><path d="M8 3v10M3 8h10" /></svg>
            Add files
          </button>
          <button className="btn" onClick={() => pickFiles(true)}>
            <svg viewBox="0 0 16 16" className="line"><path d="M1.5 4.5v8h13v-6.5h-6l-1.5-1.5z" /></svg>
            Add folder
          </button>
          <button className="btn" onClick={() => ui({ archive: true })}>
            <svg viewBox="0 0 16 16" className="line"><path d="M4.5 12.5h7a3 3 0 0 0 .4-6 4 4 0 0 0-7.7 1A2.5 2.5 0 0 0 4.5 12.5z" /></svg>
            NOAA's archive
          </button>
          <span className="rdrop">or drop files or a folder anywhere</span>
        </div>
      </div>
      <div className="rfoot">
        {last > 0 && (
          <div className="row">
            <span>Chunk <b className="num">{current}</b> of {last}</span>
            <button className="btn" disabled={current >= last} onClick={() => reviewChunk(current + 1)}
              title="Deletes this chunk's audio (its tables and your verdicts are kept), moves on to the next, and scans the one after it">
              Next chunk
            </button>
          </div>
        )}
        <div className="row">
          <span><b className="num">{done.length}</b> of {recs.length} scanned</span>
          <span><b className="num">{calls}</b> call{calls === 1 ? "" : "s"}</span>
        </div>
        <div className="row">
          <span>Tables for Raven</span>
          <div className="seg" title="The table each download button gives">
            <button className={raven === "pro" ? "on" : ""} onClick={() => setRaven("pro")}
              title="Raven Pro: a selection table (.selections.txt)">Pro</button>
            <button className={raven === "annotate" ? "on" : ""} onClick={() => setRaven("annotate")}
              title="Raven Annotate: a .raventable, which opens the recording too">Annotate</button>
          </div>
        </div>
        {savable && (
          <button className="btn primary" onClick={() => void saveTables()}
            title="Writes the tables for both Ravens into a narw-detector folder inside the recordings' folder. The browser asks for permission to edit the folder.">
            Save tables in the folder
          </button>
        )}
        <button className={`btn${savable ? "" : " primary"}`} disabled={!done.length} onClick={() => { flushReview(); downloadAll(reviewedTables()); }}
          title="The tables for both Ravens, for every recording and every review">
          Download all (.zip)
        </button>
        <button className="btn" onClick={clearRecs}
          title="Removes every recording from the list and deletes the audio this browser keeps. Your folders and reviews are kept.">
          Clear the list
        </button>
      </div>
    </aside>
  );
}
