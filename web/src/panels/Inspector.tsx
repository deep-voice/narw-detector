import { useEffect, useRef, useState } from "react";
import { exportRaven, goNextUnreviewed, setBand, toggleFlat, togglePlay, verdict } from "../actions";
import { clamp, fmtTime } from "../lib/geometry";
import { COLORMAPS, paintPatch } from "../lib/pixels";
import { useMeasure } from "../measure";
import { colorOf } from "../stage/controller";
import { view } from "../stage/view";
import {
  addLabel,
  autoLevel,
  boxesOf,
  editBox,
  liveOf,
  runModel,
  select,
  selected,
  setDisp,
  setHidden,
  setLay,
  setSpec,
  setTau,
  tauOf,
  tighten,
  ui,
  useApp,
  type Box,
  refColor,
  removeLabel,
} from "../store";
import { cropRegion, lutFor, usePatch } from "./Thumb";

const Seg = <T extends string | number>({ value, options, onPick }: { value: T; options: [T, string][]; onPick: (v: T) => void }) => (
  <div className="seg">
    {options.map(([v, label]) => (
      <button key={String(v)} className={v === value ? "on" : ""} onClick={() => onPick(v)}>{label}</button>
    ))}
  </div>
);

// ---------- Call ----------

const CROP_W = 528;
const CROP_H = 300;

function Crop({ box }: { box: Box }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const source = useApp((s) => s.source)!;
  const cmap = useApp((s) => s.disp.cmap);
  const contour = useApp((s) => s.lay.contour);
  const m = useMeasure(box);
  const region = cropRegion(box, source.duration, source.sr / 2, 0.7);
  const patch = usePatch(region, CROP_W, CROP_H);
  useEffect(() => {
    let live = true;
    patch?.promise
      .then((data) => {
        const cv = ref.current;
        if (!live || !cv) return;
        paintPatch(cv, data, CROP_W, CROP_H, lutFor(cmap));
        const c = cv.getContext("2d")!;
        const X = (t: number) => ((t - region.t0) / (region.t1 - region.t0)) * CROP_W;
        const Y = (f: number) => ((region.f1 - f) / (region.f1 - region.f0)) * CROP_H;
        const [x0, x1, y0, y1, tk] = [X(box.t0), X(box.t1), Y(box.f1), Y(box.f0), 14];
        c.strokeStyle = colorOf(box);
        c.lineWidth = 3;
        if (box.src === "user") c.setLineDash([10, 8]);
        c.beginPath();
        c.moveTo(x0 + tk, y0); c.lineTo(x0, y0); c.lineTo(x0, y1); c.lineTo(x0 + tk, y1);
        c.moveTo(x1 - tk, y0); c.lineTo(x1, y0); c.lineTo(x1, y1); c.lineTo(x1 - tk, y1);
        c.stroke();
        c.setLineDash([]);
        if (m && contour) {
          c.fillStyle = "#fff";
          for (let k = 0; k < m.contour.length; k += 2) {
            c.beginPath();
            c.arc(X(m.contour[k][0]), Y(m.contour[k][1]), 2.4, 0, 6.3);
            c.fill();
          }
        }
      })
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [patch?.key, cmap, m, contour, box.status, box.t0, box.t1, box.f0, box.f1]);
  return <canvas ref={ref} width={CROP_W} height={CROP_H} />;
}

/** The model's score for a few seconds either side of the call, with the threshold. */
function Spark({ box }: { box: Box }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const trace = useApp((s) => s.runs.find((r) => r.model === s.primary)?.trace);
  const tau = useApp((s) => (s.primary ? tauOf(s, s.primary) : 0.5));
  useEffect(() => {
    const cv = ref.current;
    if (!cv || !trace) return;
    const dpr = Math.min(2, devicePixelRatio || 1);
    const [w, h] = [cv.clientWidth, cv.clientHeight];
    cv.width = w * dpr;
    cv.height = h * dpr;
    const c = cv.getContext("2d")!;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    const [ta, tb] = [box.t0 - 3, box.t1 + 3];
    const X = (t: number) => ((t - ta) / (tb - ta)) * w;
    const Y = (v: number) => 4 + (1 - v) * (h - 8);
    c.fillStyle = "rgba(251,191,36,.12)";
    c.fillRect(X(box.t0), 0, X(box.t1) - X(box.t0), h);
    c.beginPath();
    const i0 = Math.max(0, Math.floor(ta / trace.dt));
    const i1 = Math.min(trace.values.length - 1, Math.ceil(tb / trace.dt));
    for (let i = i0; i <= i1; i++) c.lineTo(X(i * trace.dt), Y(trace.values[i]));
    c.strokeStyle = "#FBBF24";
    c.lineWidth = 1.5;
    c.lineJoin = "round";
    c.stroke();
    c.setLineDash([4, 4]);
    c.strokeStyle = "#8C9BB5";
    c.lineWidth = 1;
    c.beginPath(); c.moveTo(0, Y(tau)); c.lineTo(w, Y(tau)); c.stroke();
  }, [trace, tau, box.t0, box.t1]);
  if (!trace) return null;
  return <canvas ref={ref} className="spark" title="Model score, 3 s either side of the call" />;
}

const Tile = ({ k, v, u = "" }: { k: string; v: string | number; u?: string }) => (
  <div className="tile"><span>{k}</span><b>{v}<i>{u}</i></b></div>
);

function CallCard({ box }: { box: Box }) {
  const m = useMeasure(box);
  const live = useApp(liveOf);
  const boxes = useApp(boxesOf);
  const models = useApp((s) => s.models);
  const hasRef = boxes.some((b) => b.src === "ref");
  const ix = live.findIndex((b) => b.id === box.id);
  const [ref, mine] = [box.src === "ref", box.src === "user"];
  const modelName = models.find((x) => x.id === box.model)?.name ?? box.model;
  const state: [string, string] = mine
    ? ["mine", "Your mark"]
    : ref
      ? ["ref", box.pair ? String(modelName) : `${modelName} only`]
      : box.status === "ok" ? ["ok", "Accepted"] : box.status === "no" ? ["no", "Rejected"] : box.below ? ["no", "Below threshold"] : ["new", "Unreviewed"];
  const near = boxes.filter((o) => o.id !== box.id && o.src !== "ref" && !o.below);
  const prev = near.filter((o) => o.t1 <= box.t0 + 0.01).pop();
  const next = near.find((o) => o.t0 >= box.t1 - 0.01);
  const mid = (box.t0 + box.t1) / 2;
  const bout = near.filter((o) => Math.abs((o.t0 + o.t1) / 2 - mid) < 30).length + 1;
  return (
    <div className="cc" key={box.id}>
      <div className="cchead">
        <div>
          <h4>{box.label}</h4>
          <span className={`st ${state[0]}`} style={refColor(box)}>{state[1]}</span>
        </div>
        {!mine && <div className="score"><b>{box.score.toFixed(2)}</b><span>{modelName}</span></div>}
      </div>
      <div className="crop">
        <Crop box={box} />
        <button className="cplay" aria-label="Play this call" onClick={togglePlay}>
          <svg viewBox="0 0 16 16"><path d="M4.5 2.5v11l9-5.5z" /></svg>
        </button>
        <span className="cap">Exposed on its own{ix >= 0 ? ` · ${ix + 1} of ${live.length}` : ""}</span>
      </div>
      <div className="tiles">
        <Tile k="Start" v={fmtTime(box.t0)} />
        <Tile k="Duration" v={(box.t1 - box.t0).toFixed(2)} u=" s" />
        <Tile k="Band" v={`${Math.round(box.f0)}–${Math.round(box.f1)}`} u=" Hz" />
        {m && m.contour.length > 0 && (
          <>
            <Tile k="Peak" v={Math.round(m.peak_hz)} u=" Hz" />
            {m.sweep_hz_s !== null && <Tile k="Sweep" v={`${m.sweep_hz_s > 0 ? "+" : ""}${Math.round(m.sweep_hz_s)}`} u=" Hz/s" />}
            <Tile k="Above noise" v={Math.round(m.snr_db)} u=" dB" />
          </>
        )}
      </div>
      {box.src === "model" && <Spark box={box} />}
      <div className="chips">
        {prev && <button className="chip" onClick={() => select(prev.id, true)}>← {(box.t0 - prev.t1).toFixed(1)} s</button>}
        <span className="chip static">{bout > 1 ? `Bout of ${bout} within 30 s` : "Alone within 30 s"}</span>
        {next && <button className="chip" onClick={() => select(next.id, true)}>{(next.t0 - box.t1).toFixed(1)} s →</button>}
      </div>
      {ref ? (
        <div className="note">{box.pair ? "The model under review found this too." : "Only this reference model found it. Adopt it to keep it as your mark."}</div>
      ) : box.src === "model" && hasRef ? (
        <div className="note">{box.pair ? "A reference model found this too." : "No reference model found this one."}</div>
      ) : null}
      {!ref && (
        <>
          <Labels box={box} />
          <textarea rows={2} placeholder="Add a note" aria-label="Note" defaultValue={box.note}
            onBlur={(e) => e.target.value !== box.note && editBox(box, { note: e.target.value })} />
          <button className="chip" style={{ justifyContent: "center" }} onClick={() => void tighten()}>
            Tighten to its energy <kbd>T</kbd>
          </button>
        </>
      )}
      <div className="verd">
        {!mine && <button className="a" onClick={() => verdict("ok")}>{ref ? "Adopt" : "Accept"} <kbd>A</kbd></button>}
        <button className="x" onClick={() => verdict("no")}>{mine ? "Remove" : ref ? "Dismiss" : "Reject"} <kbd>X</kbd></button>
      </div>
    </div>
  );
}

/** The box's label: one from the list (keys 1-9 pick the first nine), or a new one, added to the
 *  list. A label taken off the list stays on the boxes that have it, and shows on theirs. */
function Labels({ box }: { box: Box }) {
  const labels = useApp((s) => s.labels);
  const [adding, setAdding] = useState(false);
  const shown = labels.includes(box.label) ? labels : [...labels, box.label];
  const add = (name: string) => {
    const label = addLabel(name);
    if (label) editBox(box, { label });
    setAdding(false);
  };
  return (
    <div className="labels">
      {shown.map((l, i) => {
        const listed = i < labels.length;
        return (
          <div key={l} className={`lab${box.label === l ? " on" : ""}`}>
            <button onClick={() => editBox(box, { label: l })} title={listed ? undefined : "Not in your list of labels"}>
              <span>{l}</span>{listed && i < 9 && <kbd>{i + 1}</kbd>}
            </button>
            {listed && l !== "upcall" && (
              <button className="del" title={`Take "${l}" off the list (boxes keep their labels)`}
                aria-label={`Remove the label ${l}`} onClick={() => removeLabel(l)}>×</button>
            )}
          </div>
        );
      })}
      {adding ? (
        <input className="lab-new" autoFocus maxLength={30} placeholder="New label, then Enter" aria-label="New label"
          onKeyDown={(e) => {
            if (e.key === "Enter") add(e.currentTarget.value);
            if (e.key === "Escape") setAdding(false);
          }}
          onBlur={() => setAdding(false)} />
      ) : (
        <button className="lab-add" onClick={() => setAdding(true)}>+ Add a label</button>
      )}
    </div>
  );
}

function CallTab() {
  const box = useApp(selected);
  if (box) return <div className="sec"><CallCard box={box} /></div>;
  return (
    <div className="sec">
      <div className="empty">
        <b>No call selected</b>
        <p>Click a detection.</p>
        <button className="chip" onClick={goNextUnreviewed}>Next unreviewed <kbd>N</kbd></button>
      </div>
    </div>
  );
}

// ---------- Display ----------

const HIST = { lo: -150, hi: 0 };

function LevelsControl() {
  const ref = useRef<HTMLCanvasElement>(null);
  const levels = useApp((s) => s.levels);
  const disp = useApp((s) => s.disp);
  useEffect(() => {
    const cv = ref.current!;
    const dpr = Math.min(2, devicePixelRatio || 1);
    const [w, h] = [cv.clientWidth, cv.clientHeight];
    if (!w) return;
    cv.width = w * dpr;
    cv.height = h * dpr;
    const c = cv.getContext("2d")!;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    const X = (db: number) => ((db - HIST.lo) / (HIST.hi - HIST.lo)) * w;
    const hh = h - 12;
    const [a, b] = [X(disp.loDb), X(disp.hiDb)];
    const lut = lutFor(disp.cmap);
    for (let x = 0; x < w; x++) {
      const k = Math.round(clamp((x - a) / (b - a), 0, 1) * 255) * 4;
      c.fillStyle = `rgb(${lut[k]},${lut[k + 1]},${lut[k + 2]})`;
      c.fillRect(x, hh + 3, 1, 9);
    }
    if (levels) {
      const { lo, step, counts } = levels.hist;
      const peak = Math.max(...counts.map((n) => Math.log1p(n)), 1);
      c.beginPath();
      c.moveTo(X(lo), hh);
      counts.forEach((n, i) => c.lineTo(X(lo + (i + 0.5) * step), hh - (Math.log1p(n) / peak) * (hh - 6)));
      c.lineTo(X(lo + counts.length * step), hh);
      c.closePath();
      c.fillStyle = "rgba(140,155,181,.3)";
      c.fill();
    }
    c.fillStyle = "rgba(5,8,15,.6)";
    c.fillRect(0, 0, a, hh);
    c.fillRect(b, 0, w - b, hh);
    c.fillStyle = "#E9EEF7";
    for (const x of [a, b]) {
      c.fillRect(x - 1, 0, 2, hh + 3);
      c.beginPath(); c.roundRect(x - 4, hh / 2 - 9, 8, 18, 3); c.fill();
    }
  }, [levels, disp.loDb, disp.hiDb, disp.cmap]);

  // The sliders move the same black and white points: brightness their middle (right is
  // brighter), contrast the dB between them (right is narrower).
  const mid = (disp.loDb + disp.hiDb) / 2;
  const range = disp.hiDb - disp.loDb;
  const setWindow = (m: number, r: number) => setDisp({ loDb: m - r / 2, hiDb: m + r / 2, auto: false });

  const onDown = (e: React.PointerEvent<HTMLDivElement>) => {
    const el = e.currentTarget;
    el.setPointerCapture(e.pointerId);
    const r = el.getBoundingClientRect();
    const dbAt = (ev: { clientX: number }) => HIST.lo + ((ev.clientX - r.left) / r.width) * (HIST.hi - HIST.lo);
    const start = { db: dbAt(e), lo: disp.loDb, hi: disp.hiDb };
    const [da, db] = [Math.abs(start.db - disp.loDb), Math.abs(start.db - disp.hiDb)];
    const mode = Math.min(da, db) < 5 ? (da < db ? "lo" : "hi") : "mid";
    const move = (ev: PointerEvent) => {
      const d = dbAt(ev);
      if (mode === "lo") setDisp({ loDb: Math.min(d, start.hi - 6), auto: false });
      else if (mode === "hi") setDisp({ hiDb: Math.max(d, start.lo + 6), auto: false });
      else setDisp({ loDb: start.lo + d - start.db, hiDb: start.hi + d - start.db, auto: false });
    };
    const up = () => {
      el.removeEventListener("pointermove", move);
      el.removeEventListener("pointerup", up);
    };
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerup", up);
  };
  return (
    <>
      <div className="lv" onPointerDown={onDown} title="Drag the edges to set black and white points. Drag the middle for brightness.">
        <canvas ref={ref} />
      </div>
      <div className="row lvr"><span>Brightness</span>
        <input type="range" min={-HIST.hi} max={-HIST.lo} step={1} value={-mid} aria-label="Brightness"
          onChange={(e) => setWindow(-e.target.valueAsNumber, range)} />
      </div>
      <div className="row lvr"><span>Contrast</span>
        <input type="range" min={HIST.lo - HIST.hi} max={-6} step={1} value={-range} aria-label="Contrast"
          onChange={(e) => setWindow(mid, -e.target.valueAsNumber)} />
      </div>
      <div className="row">
        <span>Floor <b className="num">{disp.loDb.toFixed(0)} dB</b></span>
        <span>Range <b className="num">{(disp.hiDb - disp.loDb).toFixed(0)} dB</b></span>
      </div>
    </>
  );
}

function DisplayTab() {
  const spec = useApp((s) => s.spec);
  const overlap = useApp((s) => s.overlap);
  const disp = useApp((s) => s.disp);
  const lay = useApp((s) => s.lay);
  const source = useApp((s) => s.source);
  const meta = useApp((s) => s.meta);
  const nyq = source ? source.sr / 2 : 1000;
  const bands: [string, number, number][] = [
    ["Upcall band", 50, 350],
    ["0–500 Hz", 0, 500],
    ...(nyq > 1000 ? [["0–1 kHz", 0, 1000] as [string, number, number]] : []),
    ["Full band", 0, nyq],
  ];
  return (
    <>
      <div className="sec">
        <h3>Levels <button onClick={autoLevel} title="Anchor on the recording's noise floor (L)">Auto</button></h3>
        <LevelsControl />
        <div className="chips">
          {Object.keys(COLORMAPS).map((c) => (
            <button key={c} className={`chip${disp.cmap === c ? " on" : ""}`} onClick={() => setDisp({ cmap: c })}>
              <i style={{ background: `linear-gradient(90deg,${COLORMAPS[c].join(",")})` }} />
              {c[0].toUpperCase() + c.slice(1)}
            </button>
          ))}
        </div>
      </div>
      <div className="sec">
        <h3>Spectrogram</h3>
        <div className="row"><span>FFT size</span>
          <Seg value={spec.nfft} options={[[128, "128"], [256, "256"], [512, "512"], [1024, "1024"], [2048, "2048"]]} onPick={(nfft) => void setSpec({ nfft })} />
        </div>
        <div className="row"><span>Overlap</span>
          <Seg value={overlap} options={[[0.5, "50%"], [0.75, "75%"], [0.875, "87.5%"], [0.9375, "93.75%"]]} onPick={(v) => void setSpec({ overlap: v })} />
        </div>
        <div className="row"><span>Window</span>
          <Seg value={spec.window} options={[["hann", "Hann"], ["hamming", "Hamming"], ["blackman", "Blackman"]]} onPick={(window) => void setSpec({ window })} />
        </div>
        <div className="row"><span title="Interpolates the frequency axis. It adds smoothness, not resolution.">Zero padding</span>
          <Seg value={spec.pad} options={[[1, "1×"], [2, "2×"], [4, "4×"]]} onPick={(pad) => void setSpec({ pad })} />
        </div>
        {meta && source && (
          <div className="note num">
            {(source.sr / spec.nfft).toFixed(1)} Hz resolution · {Math.round(meta.hop_s * 1000)} ms step · {meta.bins} rows
          </div>
        )}
        <div className="chips">
          {bands.filter((b) => b[2] <= nyq).map(([name, f0, f1]) => (
            <button key={name} className="chip" onClick={() => setBand(f0, f1)}>{name}</button>
          ))}
          <button className="chip" onClick={() => view.setTime(0, view.duration)}>Whole file</button>
        </div>
        <div className="row">
          <span title="Subtracts each frequency's median level. For the eye only; the model never sees it.">Flatten noise <kbd>D</kbd></span>
          <button className={`sw${disp.flat ? " on" : ""}`} aria-label="Flatten noise" onClick={toggleFlat} />
        </div>
        <div className="chips">
          {(["wave", "slice", "contour", "marks"] as const).map((k) => (
            <button key={k} className={`chip${lay[k] ? " on" : ""}`} onClick={() => setLay({ [k]: !lay[k] })}>
              {{ wave: "Waveform", slice: "Spectrum slice", contour: "Contour", marks: "Your marks" }[k]}
            </button>
          ))}
        </div>
      </div>
    </>
  );
}

// ---------- Models ----------

function ModelsTab() {
  const models = useApp((s) => s.models);
  const runs = useApp((s) => s.runs);
  const primary = useApp((s) => s.primary);
  const hidden = useApp((s) => s.hidden);
  const job = useApp((s) => s.job);
  const source = useApp((s) => s.source);
  const failed = useApp((s) => s.failed);
  const state = useApp((s) => s);
  const boxes = useApp(boxesOf);
  const mine = boxes.filter((b) => b.src === "model");
  const above = mine.filter((b) => !b.below);
  const ok = above.filter((b) => b.status === "ok").length;
  const no = above.filter((b) => b.status === "no").length;
  const marks = boxes.filter((b) => b.src === "user").length;
  const prim = models.find((m) => m.id === primary);
  const tau = primary ? tauOf(state, primary) : 0.5;
  const off = prim ? Math.abs(tau - prim.threshold) > 0.004 : false;
  return (
    <>
      <div className="sec">
        <h3>Models</h3>
        {!models.length && <div className="note">Open a recording to see the models.</div>}
        {models.map((m) => {
          const run = runs.find((r) => r.model === m.id);
          const running = job?.model === m.id;
          const isPrimary = primary === m.id;
          return (
            <div key={m.id} className={`model${isPrimary ? " primary" : ""}`}>
              <div className="head">
                <i className="swt" style={{ background: isPrimary ? "var(--amber)" : m.color }} />
                <div><b>{m.name}</b><span>{m.description}</span></div>
                {run && <button className={`sw${hidden[m.id] ? "" : " on"}`} aria-label={`Show ${m.name}`} onClick={() => setHidden(m.id, !hidden[m.id])} />}
              </div>
              {!m.available && <div className="note off">{m.reason ?? "Not available"}</div>}
              {failed[m.id] && <div className="note">{failed[m.id]}</div>}
              <div className="row">
                <button className="run" disabled={!m.available || !source || !!job} onClick={() => void runModel(m.id)}>
                  {running && <i style={{ width: `${job.progress * 100}%` }} />}
                  <span>{running ? `Scanning ${Math.round(job.progress * 100)}%` : m.reference ? (run ? "Look up again" : "Look up for this recording") : run ? "Run again" : "Run on this recording"}</span>
                </button>
                {run && !isPrimary && <button className="chip" onClick={() => ui({ primary: m.id })}>Review this</button>}
              </div>
              {run && <span>{run.detections.length} detections{isPrimary ? " · under review" : " · shown for reference"}</span>}
            </div>
          );
        })}
      </div>
      {prim && (
        <div className="sec">
          <h3>Threshold <button onClick={() => setTau(prim.id, prim.threshold)}>Reset</button></h3>
          <div className="row"><span>{prim.name}</span><b className="num" style={{ color: "var(--amber)" }}>{tau.toFixed(2)}</b></div>
          <input type="range" min={Math.max(0.01, prim.floor)} max={0.99} step={0.01} value={tau} aria-label="Detection threshold"
            onChange={(e) => setTau(prim.id, +e.target.value)} />
          <div className={`note${off ? " off" : ""}`}>
            {off
              ? `The tables and call counts use it too. The model's operating point is ${prim.threshold.toFixed(2)}.`
              : "The model's operating point. The tables and call counts use it."}
          </div>
          <div className="bar">
            {above.length > 0 && (
              <>
                <i style={{ width: `${(ok / above.length) * 100}%`, background: "var(--green)" }} />
                <i style={{ width: `${(no / above.length) * 100}%`, background: "var(--slate)" }} />
                <i style={{ width: `${((above.length - ok - no) / above.length) * 100}%`, background: "var(--amber)", opacity: 0.45 }} />
              </>
            )}
          </div>
          <div className="note">
            {mine.length} detections · {above.length} above threshold
            {models.some((m) => m.reference) ? ` · ${above.filter((b) => b.pair).length} also found by a reference model` : ""}
            {marks ? ` · ${marks} marked by hand` : ""}
          </div>
        </div>
      )}
      <div className="sec">
        <h3>Your review</h3>
        <div className="chips">
          <button className="chip" disabled={!source} onClick={() => void exportRaven()}>Download reviewed table</button>
        </div>
        <div className="note">
          A Raven selection table of the detections above the threshold and every one you judged, with your
          marks, plus Score, Status and Notes columns. Your review is kept in this browser: drop the same file
          again to pick it up.
        </div>
      </div>
    </>
  );
}

export function Inspector() {
  const tab = useApp((s) => s.tab);
  return (
    <aside className="insp">
      <div className="tabs">
        <Seg value={tab} options={[["call", "Call"], ["view", "Display"], ["models", "Models"]]} onPick={(t) => ui({ tab: t })} />
      </div>
      {tab === "call" ? <CallTab /> : tab === "view" ? <DisplayTab /> : <ModelsTab />}
    </aside>
  );
}
