import { useEffect, useMemo, useRef, useState } from "react";
import { commands, KEY_HELP } from "../actions";
import { fmtTime } from "../lib/geometry";
import { view } from "../stage/view";
import { ui, useApp } from "../store";

/** Typing "1:23" or "83" offers a jump to that time. */
function timeCommand(q: string) {
  const m = q.match(/^(?:(\d+):)?(?:(\d+):)?(\d+(?:\.\d+)?)$/);
  if (!m) return null;
  const parts = [m[1], m[2], m[3]].filter((x) => x !== undefined).map(Number);
  const t = parts.reduce((acc, v) => acc * 60 + v, 0);
  if (t > view.duration) return null;
  return {
    name: `Go to ${fmtTime(t)}`,
    key: "↵",
    run: () => {
      const span = view.target.t1 - view.target.t0;
      view.cursor = t;
      view.setTime(t - span / 2, t + span / 2);
    },
  };
}

export function Palette() {
  const open = useApp((s) => s.palette);
  // Mounted only while open, so every opening starts with an empty query.
  return open ? <PaletteSheet /> : null;
}

function PaletteSheet() {
  const [q, setQ] = useState("");
  const [i, setI] = useState(0);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => input.current?.focus(), []);
  const list = useMemo(() => {
    const words = q.trim().toLowerCase().split(/\s+/);
    const hits = commands().filter((c) => words.every((w) => c.name.toLowerCase().includes(w)));
    const jump = timeCommand(q.trim());
    return jump ? [jump, ...hits] : hits;
  }, [q]);
  const run = (k: number) => {
    ui({ palette: false });
    list[k]?.run();
  };
  return (
    <div className="veil" onClick={(e) => e.target === e.currentTarget && ui({ palette: false })}>
      <div className="sheet">
        <input ref={input} type="text" value={q} placeholder="Run a model, 1:23, colormap viridis" autoComplete="off" aria-label="Search actions"
          onChange={(e) => { setQ(e.target.value); setI(0); }}
          onKeyDown={(e) => {
            e.stopPropagation();
            if (e.key === "ArrowDown") { setI(Math.min(list.length - 1, i + 1)); e.preventDefault(); }
            else if (e.key === "ArrowUp") { setI(Math.max(0, i - 1)); e.preventDefault(); }
            else if (e.key === "Enter") run(i);
            else if (e.key === "Escape") ui({ palette: false });
          }} />
        <ul>
          {list.length === 0 && <li>No matching action</li>}
          {list.map((c, k) => (
            <li key={c.name} className={k === i ? "on" : ""} onClick={() => run(k)} ref={(el) => { if (k === i) el?.scrollIntoView({ block: "nearest" }); }}>
              <span>{c.name}</span>{c.key && <kbd>{c.key}</kbd>}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

/** The guide: how the app is used from start to end, then every key. Opened by ? (top right, or
 *  the key) and from the start page; docs/web.md says the same at length. */
export function Help() {
  const open = useApp((s) => s.help);
  const keys = useApp((s) => Math.min(s.labels.length, 9));
  if (!open) return null;
  return (
    <div className="veil" onClick={(e) => e.target === e.currentTarget && ui({ help: false })}>
      <div className="sheet guide" role="dialog" aria-label="How to use the detector">
        <div className="howto">
          <h2>How it works</h2>
          <ol>
            <li><b>Add recordings.</b> Drop WAV, FLAC or AIFF files, or a folder, anywhere on the page, or
              choose them, or pick them from NOAA's archive. Nothing is uploaded: it all runs in this browser.</li>
            <li><b>Let it scan.</b> One recording at a time, about a minute for 4 hours of audio. Each row
              then shows its number of calls; <i>With calls</i> lists only those with some.</li>
            <li><b>Review.</b> Click a recording. <kbd>J</kbd> next detection, <kbd>Space</kbd> play,
              {" "}<kbd>A</kbd> accept, <kbd>X</kbd> reject, <kbd>1</kbd>–<kbd>{keys}</kbd> label. Drag on the
              spectrogram to mark a call the model missed.</li>
            <li><b>Download the tables.</b> <i>Reviewed table</i> (top right) for the open recording, or
              {" "}<i>Download all</i> below the list. Chrome and Edge can save them into your folder.</li>
          </ol>
        </div>
        <div className="howto">
          <h2>The tables</h2>
          <p>The <b>scan table</b> (a row's download button) has the model's detections at the threshold.
            The <b>reviewed table</b> adds every detection you judged and every box you drew, each with its
            label (<i>Tags</i>), <i>Status</i> (accepted, rejected or unreviewed) and note: rejected ones stay,
            marked rejected. Both come for Raven Pro or Raven Annotate, as <i>Tables for</i> below the list
            is set.</p>
        </div>
        <div className="howto">
          <h2>Good to know</h2>
          <ul>
            <li>The threshold (<i>Models</i> tab) sets which detections count, in the call counts and the
              tables. <i>Reset</i> goes back to the model's, 0.5926.</li>
            <li><i>+ Add a label</i> (<i>Call</i> tab) adds a label of your own; the × on a label takes it
              off the list.</li>
            <li>Scans and reviews are saved in this browser, and the list comes back after a reload.</li>
            <li>Slow? A private window runs the model on one core. <i>Report a bug</i> shows it as
              {" "}<i>Threads</i>.</li>
            <li>Something wrong? <button className="link" onClick={() => ui({ help: false, report: true })}>Report a bug</button></li>
          </ul>
        </div>
        <div className="keys">
          <h2>Keyboard</h2>
          {KEY_HELP.map(([k, d]) => [<kbd key={k}>{k}</kbd>, <span key={`${k}d`}>{d}</span>])}
        </div>
      </div>
    </div>
  );
}

export function Toast() {
  const toast = useApp((s) => s.toast);
  const [on, setOn] = useState(false);
  useEffect(() => {
    if (!toast.n) return;
    setOn(true);
    const t = setTimeout(() => setOn(false), 1800);
    return () => clearTimeout(t);
  }, [toast.n]);
  return <div className={`toast${on ? " on" : ""}`} role="status">{toast.msg}</div>;
}
