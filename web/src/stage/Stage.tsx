import { useEffect, useRef, useState } from "react";
import { verdict } from "../actions";
import { reading } from "../engine/api";
import { fmtTime } from "../lib/geometry";
import { Thumb } from "../panels/Thumb";
import {
  listedOf,
  refColor,
  select,
  setHidden,
  shortName,
  selected,
  tighten,
  ui,
  useApp,
  type Box,
} from "../store";
import { Controller, togglePlay } from "./controller";
import { view } from "./view";

let current: Controller | null = null;
export const stage = () => current;
export { togglePlay };

/** Before the first picture: the recording is being read (decoded and resampled to 2 kHz). */
function Waiting() {
  const busy = useApp((s) => s.busy);
  const [read, setRead] = useState(0);
  useEffect(() => {
    reading.onProgress = setRead;
    return () => { reading.onProgress = () => {}; };
  }, []);
  return (
    <div className="welcome">
      <div className="waiting">
        {busy ? <><span className="spin" /> {busy} · {Math.round(read * 100)}%</> : "Choose a recording on the left."}
      </div>
    </div>
  );
}

export function Card({ box, w, h, onOpen }: { box: Box; w: number; h: number; onOpen?: () => void }) {
  const sel = useApp((s) => s.sel === box.id);
  const cls = [
    "card",
    box.src === "user" ? "user" : box.src === "ref" ? "ref" : "",
    box.status === "ok" ? "ok" : box.status === "no" ? "no" : "",
    box.below ? "ghost" : "",
    sel ? "sel" : "",
  ].join(" ");
  return (
    <button className={cls} style={refColor(box)} onClick={() => select(box.id, true)} onDoubleClick={onOpen}>
      <Thumb box={box} w={w} h={h} />
      <div className="m">
        <span>{box.src === "user" ? "marked" : box.score.toFixed(2)}</span>
        <span>{fmtTime(box.t0, 0)}</span>
        {box.pair && box.src !== "ref" && <i className="ag" title="Another model found this too" />}
        <i className="dot" />
      </div>
    </button>
  );
}

const SHEET_MAX = 240;

function ContactSheet() {
  const listed = useApp(listedOf);
  const strongest = [...listed].sort((a, b) => b.score - a.score).slice(0, SHEET_MAX);
  return (
    <div className="gallery">
      <h2>Contact sheet</h2>
      <p>
        {listed.length > SHEET_MAX ? `The strongest ${SHEET_MAX} of ${listed.length} detections. ` : "Every detection, strongest first. "}
        Each thumbnail is exposed on its own so a faint call stays readable. Click to select, A to accept, X
        to reject, Enter to open it in the timeline.
      </p>
      <div className="grid">
        {strongest.map((b) => (
          <Card key={b.id} box={b} w={148} h={92} onOpen={() => ui({ gallery: false })} />
        ))}
      </div>
    </div>
  );
}

function CallBar() {
  const b = useApp(selected);
  return (
    <>
      <button onClick={togglePlay} title="Play (Space)" aria-label="Play this call">
        <svg viewBox="0 0 16 16"><path d="M4.5 2.5v11l9-5.5z" /></svg>
      </button>
      <button className="ok" onClick={() => verdict("ok")} hidden={b?.src === "user"}>
        {b?.src === "ref" ? "Adopt" : "Accept"} <kbd>A</kbd>
      </button>
      <button className="no" onClick={() => verdict("no")}>
        {b?.src === "ref" ? "Dismiss" : b?.src === "user" ? "Remove" : "Reject"} <kbd>X</kbd>
      </button>
      <button onClick={() => void tighten()} title="Tighten to its energy (T)" hidden={b?.src === "ref"}>
        Tighten
      </button>
    </>
  );
}

/** Which models' boxes are on the picture, each in its colour; a click shows or hides one. Shown
 * once a second model has results, since one model needs no key. */
function Legend() {
  const runs = useApp((s) => s.runs);
  const models = useApp((s) => s.models);
  const primary = useApp((s) => s.primary);
  const hidden = useApp((s) => s.hidden);
  const taus = useApp((s) => s.taus);
  const shown = runs.flatMap((run) => {
    const m = models.find((x) => x.id === run.model);
    return m ? [{ m, run }] : [];
  });
  if (shown.length < 2) return null;
  return (
    <div className="float live legend">
      {shown.map(({ m, run }) => {
        const isPrimary = m.id === primary;
        const tau = taus[m.id] ?? m.threshold;
        const n = run.detections.filter((d) => d.score >= tau).length;
        return (
          <button key={m.id} className={hidden[m.id] ? "off" : ""} onClick={() => setHidden(m.id, !hidden[m.id])}
            title={`${hidden[m.id] ? "Show" : "Hide"} ${m.name}${isPrimary ? " (under review)" : ""}`}>
            <i style={{ background: isPrimary ? "var(--amber)" : m.color }} />
            {shortName(m)} <span>{n}</span>
          </button>
        );
      })}
    </div>
  );
}

export function Stage({ clock }: { clock: React.RefObject<HTMLElement> }) {
  const r = {
    wrap: useRef<HTMLDivElement>(null),
    gl: useRef<HTMLCanvasElement>(null),
    fx: useRef<HTMLCanvasElement>(null),
    ov: useRef<HTMLCanvasElement>(null),
    wave: useRef<HTMLCanvasElement>(null),
    score: useRef<HTMLCanvasElement>(null),
    ruler: useRef<HTMLCanvasElement>(null),
    hud: useRef<HTMLDivElement>(null),
    zoom: useRef<HTMLSpanElement>(null),
    bar: useRef<HTMLDivElement>(null),
  };
  const [glError, setGlError] = useState<string | null>(null);
  const source = useApp((s) => s.source);
  const wave = useApp((s) => s.lay.wave);
  const flat = useApp((s) => s.disp.flat);
  const gallery = useApp((s) => s.gallery);
  const playing = useApp((s) => s.playing);
  const selId = useApp((s) => s.sel);

  useEffect(() => {
    try {
      current = new Controller({
        wrap: r.wrap.current!, gl: r.gl.current!, fx: r.fx.current!, ov: r.ov.current!, wave: r.wave.current!,
        score: r.score.current!, ruler: r.ruler.current!, hud: r.hud.current!, zoom: r.zoom.current!,
        bar: r.bar.current!, clock: clock.current,
      });
    } catch (e) {
      setGlError(e instanceof Error ? e.message : String(e));
    }
    return () => {
      current?.dispose();
      current = null;
    };
  }, []);

  return (
    <section className="stage">
      <div className="cv ovWrap" title="The whole recording. Peak-hold, so it reads hotter than the detail view. Drag to move.">
        <canvas ref={r.ov} />
      </div>
      <div className="cv waveWrap" hidden={!wave} title="Waveform at one scale for the whole recording. Drag to pan.">
        <canvas ref={r.wave} />
      </div>
      <div className={`cv specWrap${playing ? " playing" : ""}`} ref={r.wrap}>
        <canvas ref={r.gl} />
        <canvas ref={r.fx} />
        <div className="float hud" ref={r.hud} hidden={!source} />
        {source && <Legend />}
        <div className="float live zoomchip" hidden={!source}>
          <span ref={r.zoom} />
          {flat && <span className="tagf">flattened</span>}
          <button onClick={() => view.fit()} title="The whole recording, 0–1 kHz (F)">Fit</button>
        </div>
        <div className="tbarPos" ref={r.bar} hidden>
          <div className="tbar" key={selId ?? "none"}>
            <CallBar />
          </div>
        </div>
        {gallery && source && <ContactSheet />}
        {!source && <Waiting />}
        {glError && <div className="welcome"><div><h1>Graphics problem</h1><p>{glError}</p></div></div>}
      </div>
      <div className="cv scoreWrap" title="Model score over time. Drag to move the threshold.">
        <canvas ref={r.score} />
      </div>
      <div className="cv rulerWrap">
        <canvas ref={r.ruler} />
      </div>
    </section>
  );
}
