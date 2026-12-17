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

export function Help() {
  const open = useApp((s) => s.help);
  const keys = useApp((s) => Math.min(s.labels.length, 9));
  if (!open) return null;
  return (
    <div className="veil" onClick={(e) => e.target === e.currentTarget && ui({ help: false })}>
      <div className="sheet">
        <div className="howto">
          <h2>Reviewing</h2>
          <ol>
            <li><kbd>J</kbd> next detection, <kbd>Space</kbd> play</li>
            <li><kbd>A</kbd> accept, <kbd>X</kbd> reject, <kbd>1</kbd>–<kbd>{keys}</kbd> label</li>
            <li>Drag to mark a missed call</li>
            <li>Reviewed table: top right. Reviews are saved in this browser.</li>
            <li>Something wrong? <button className="link" onClick={() => ui({ help: false, report: true })}>Report a bug</button></li>
          </ol>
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
