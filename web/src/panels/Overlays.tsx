import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { commands, KEY_HELP } from "../actions";
import addPic from "../guide/1-start.webp";
import scanPic from "../guide/2-list.webp";
import reviewPic from "../guide/3-review.webp";
import downloadPic from "../guide/4-export.webp";
import speedPic from "../guide/5-speed.webp";
import stripPic from "../guide/6-strip.webp";
import panelPic from "../guide/7-panel.webp";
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

const Icon = ({ d }: { d: string }) => (
  <svg viewBox="0 0 16 16" className="line" aria-hidden="true"><path d={d} /></svg>
);

/** A picture of the app with numbered call-outs (the shared user guide's): retake it when the
 *  screen it shows changes. Its size keeps the sheet from jumping while it loads. */
interface Pic { src: string; w: number; h: number; alt: string; max?: number }

/** One part of the guide: a heading, a picture, a few words. */
function Part({ title, pic, children }: { title: string; pic?: Pic; children: ReactNode }) {
  return (
    <section className="gpart">
      <h3>{title}</h3>
      {pic && <img src={pic.src} width={pic.w} height={pic.h} alt={pic.alt} loading="lazy" style={{ maxWidth: pic.max }} />}
      {children}
    </section>
  );
}

const PIC = {
  add: { src: addPic, w: 1376, h: 1182, max: 520, alt: "The start page: drop recordings or a folder, choose them, or take them from NOAA’s archive" },
  scan: { src: scanPic, w: 1440, h: 938, alt: "The recordings list: each row with its number of calls, the With calls filter, and buttons to add more" },
  review: { src: reviewPic, w: 1440, h: 960, alt: "Reviewing: the detection with Accept and Reject, the labels and the play button" },
  download: { src: downloadPic, w: 1440, h: 960, alt: "Downloading: the reviewed table, a row’s scan table, Raven Pro or Annotate and Download all, and the threshold" },
  strip: { src: stripPic, w: 1440, h: 309, alt: "The strip of detections at the bottom, each with its score and time, and the model’s score over time above it" },
  speed: { src: speedPic, w: 1440, h: 285, alt: "The play button and the speeds, 1× to 8×" },
  panel: { src: panelPic, w: 1440, h: 1279, alt: "The right panel’s three tabs: Call, Display and Models" },
};

/** The guide: the four steps, each with a picture, then the extras and every key. Opened by ? (top
 *  right, or the key) and from the start page; docs/web.md says the same at length. */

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
          <Part title="1. Add recordings" pic={PIC.add}>
            <p>WAV, FLAC or AIFF: files, a whole folder, or recordings from NOAA’s archive.</p>
          </Part>
          <Part title="2. Let it scan" pic={PIC.scan}>
            <p>It runs by itself, one recording at a time. Each row then shows its number of calls.</p>
          </Part>
          <Part title="3. Review the detections" pic={PIC.review}>
            <p><kbd>J</kbd> / <kbd>K</kbd> step through them, <kbd>Space</kbd> plays, <kbd>A</kbd> accepts,{" "}
              <kbd>X</kbd> rejects, <kbd>1</kbd>–<kbd>9</kbd> label. Drag on the spectrogram to mark a call it missed.</p>
          </Part>
          <Part title="4. Download the tables" pic={PIC.download}>
            <p>The reviewed table keeps every detection you judged, rejected ones too, with its label, status and notes.</p>
          </Part>
          <h2 className="h2b">Extras</h2>
          <Part title="Browse the detections" pic={PIC.strip}>
            <p>The strip at the bottom has every detection, with the model’s score (0 to 1) and its time. Click one
              to go to it. The line above the strip is the score over time.</p>
          </Part>
          <Part title="Listen faster" pic={PIC.speed}>
            <p>Play at 1×, 2×, 4× or 8×. Faster raises the pitch, so a low upcall is easier to hear.</p>
          </Part>
          <Part title="The panel on the right" pic={PIC.panel}>
            <ul>
              <li><b>Call:</b> the selected detection: its model score, a close-up you can play, its measurements,
                label and note.</li>
              <li><b>Display:</b> how the spectrogram looks: brightness, colours, frequency band. It changes only the
                picture, not the detections.</li>
              <li><b>Models:</b> the threshold. Detections that score at or above it count, in the call counts, the
                boxes and the tables. A lower threshold finds more calls and more false alarms. <i>Reset</i> goes
                back to the model’s 0.59. You can also drag the dashed line on the score lane.</li>
            </ul>
          </Part>
          <Part title="Good to know">
            <ul>
              <li>Reviews are kept in this browser. Download the tables to keep them for good.</li>
              <li>Opened a folder in Chrome or Edge? The app keeps a 2 kHz copy of each recording in
                a <i>narw-detector</i> folder inside it, so the recordings open in about a second next
                time. <i>Save tables in the folder</i> puts the tables there too. Your recordings are never
                changed.</li>
              <li>Slow scan? <i>Report a bug</i> (top right) shows <i>Threads</i>: if it says one thread, reload
                once. A private window runs on one.</li>
            </ul>
          </Part>
          <p className="gfoot">Nothing is uploaded: your recordings stay on your computer.{" "}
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
