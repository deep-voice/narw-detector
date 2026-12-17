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
const Icon = ({ d }: { d: string }) => (
  <svg viewBox="0 0 16 16" className="line" aria-hidden="true"><path d={d} /></svg>
);

export function Help() {
  const open = useApp((s) => s.help);
  if (!open) return null;
  return (
    <div className="veil" onClick={(e) => e.target === e.currentTarget && ui({ help: false })}>
      <div className="sheet guide" role="dialog" aria-label="How to use the detector">
        <div className="howto">
          <h2>How it works</h2>
          <div className="flow">
            <div className="step">
              <Icon d="M1.5 4.5v8h13v-6.5h-6l-1.5-1.5z" />
              <b>1 · Add</b>
              <span>Drop files or a folder anywhere</span>
            </div>
            <div className="step">
              <Icon d="M1 8h2.5l1.5-4.5 2.5 9 2-6.5 1.5 2H15" />
              <b>2 · Scan</b>
              <span>Runs by itself and counts the calls</span>
            </div>
            <div className="step">
              <Icon d="M3 8.5l3 3 7-7" />
              <b>3 · Review</b>
              <span>Listen, then accept, reject or label</span>
            </div>
            <div className="step">
              <Icon d="M8 2.5v8M4.5 7 8 10.5 11.5 7M3 13.5h10" />
              <b>4 · Download</b>
              <span>Tables for Raven Pro or Annotate</span>
            </div>
          </div>
          <h2 className="h2b">On screen</h2>
          <div className="flow tips">
            <div className="step">
              <Icon d="M1.5 5h4v6h-4zM6 5h4v6H6zM10.5 5h4v6h-4z" />
              <b>Bottom strip</b>
              <span>Every detection and its score: click one</span>
            </div>
            <div className="step">
              <Icon d="M2 4l5 4-5 4zM8.5 4l5 4-5 4z" />
              <b>Speed</b>
              <span>1× to 8×: faster is easier to hear</span>
            </div>
            <div className="step">
              <Icon d="M2.5 4.5h11M2.5 8h11M2.5 11.5h11M5 3v3M10 6.5v3M7 10v3" />
              <b>Call · Display</b>
              <span>The call's details; how the picture looks</span>
            </div>
            <div className="step">
              <Icon d="M1 13c3 0 3-9 7-9s4 9 7 9M1 7.5h2M5 7.5h2M9 7.5h2M13 7.5h2" />
              <b>Threshold</b>
              <span>Models tab: which detections count</span>
            </div>
          </div>
          <p className="gfoot">Nothing is uploaded; scans and reviews stay in this browser.{" "}
            <button className="link" onClick={() => ui({ help: false, report: true })}>Report a bug</button></p>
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
