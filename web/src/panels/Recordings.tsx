// The recordings on the page: the detector's queue, what it found in each, and the tables.
import { memo } from "react";
import { pickFiles, saveTables } from "../actions";
import { fmtTime } from "../lib/geometry";
import { reviewedTables } from "../engine/api";
import { downloadAll, downloadTable, remove, setRaven, tableName, useRecs, type Rec } from "../engine/recordings";
import { flushReview, openRec, ui, useApp } from "../store";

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
  if (rec.state === "failed") return <span className="rs bad" title={rec.error}>{rec.error}</span>;
  if (rec.state === "waiting") {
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
  return (
    <span className="rs">
      <b className={`num${rec.calls ? " hit" : ""}`}>{rec.calls}</b> call{rec.calls === 1 ? "" : "s"}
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
      {rec.state === "done" ? (
        <button className="ib" title={`Download ${tableName(rec.path)}`} aria-label="Download its table"
          onClick={() => downloadTable(rec)}>
          <svg viewBox="0 0 16 16" className="line"><path d="M8 2.5v8M4.5 7 8 10.5 11.5 7M3 13.5h10" /></svg>
        </button>
      ) : rec.state !== "scanning" ? (
        <button className="ib" title="Remove from the list" aria-label="Remove" onClick={() => remove(rec.id)}>
          <svg viewBox="0 0 16 16" className="line"><path d="M4.5 4.5l7 7M11.5 4.5l-7 7" /></svg>
        </button>
      ) : null}
    </div>
  );
});

export function Recordings() {
  const recs = useRecs((s) => s.recs);
  const skipped = useRecs((s) => s.skipped);
  const openId = useApp((s) => s.source?.sid);
  const done = recs.filter((r) => r.state === "done");
  const calls = done.reduce((n, r) => n + (r.calls ?? 0), 0);
  const savable = done.some((r) => r.root);
  const raven = useRecs((s) => s.raven);
  return (
    <aside className="recs">
      <div className="rhead">
        <h3>Recordings <span className="num">{recs.length}</span></h3>
      </div>
      <ModelStatus />
      <div className="rlist">
        {recs.map((r) => <Row key={r.id} rec={r} open={r.id === openId} />)}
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
        </div>
      </div>
      <div className="rfoot">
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
            title="Writes the tables for both Ravens next to each recording. The browser asks for permission to edit the folder.">
            Save tables in the folder
          </button>
        )}
        <button className={`btn${savable ? "" : " primary"}`} disabled={!done.length} onClick={() => { flushReview(); downloadAll(reviewedTables()); }}
          title="The tables for both Ravens, for every recording and every review">
          Download all (.zip)
        </button>
      </div>
    </aside>
  );
}
