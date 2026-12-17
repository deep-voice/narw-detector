import { forwardRef } from "react";
import { exportRaven, fileWhen, goNextUnreviewed, setSpeed, step, togglePlay, toggleSolo } from "../actions";
import { fmtTime } from "../lib/geometry";
import { setGain } from "../audio/player";
import { boxesOf, setPlayback, stepRec, ui, useApp } from "../store";
import { tableName, useRecs } from "../engine/recordings";

const Chevron = ({ d }: { d: string }) => (
  <svg viewBox="0 0 16 16" className="line"><path d={d} /></svg>
);

function Progress() {
  const boxes = useApp(boxesOf);
  const stamps = useApp((s) => s.stamps);
  const mine = boxes.filter((b) => b.src === "model" && !b.below);
  const done = mine.filter((b) => b.status !== "new").length;
  const minutes = stamps.length >= 3 ? Math.max(2000, stamps[stamps.length - 1] - stamps[0]) / 60000 : 0;
  const pace = minutes ? Math.round((stamps.length - 1) / minutes) : 0;
  return (
    <button className="prog" title="Next unreviewed (N)" onClick={goNextUnreviewed}>
      <svg viewBox="0 0 20 20">
        <circle cx="10" cy="10" r="7.5" fill="none" stroke="var(--ink-3)" strokeWidth="3" />
        <circle cx="10" cy="10" r="7.5" fill="none" stroke="var(--green)" strokeWidth="3" strokeLinecap="round"
          strokeDasharray={`${mine.length ? (done / mine.length) * 47.1 : 0} 100`} />
      </svg>
      <span className="num">{done} of {mine.length} reviewed{pace ? ` · ${pace}/min` : ""}</span>
    </button>
  );
}

export const TopBar = forwardRef<HTMLElement>(function TopBar(_, clock) {
  useRecs((s) => s.raven);
  const source = useApp((s) => s.source);
  const speed = useApp((s) => s.speed);
  const louderDb = useApp((s) => s.louderDb);
  const solo = useApp((s) => s.solo);
  const playing = useApp((s) => s.playing);
  const when = source ? fileWhen(source.name) : null;
  return (
    <header className="top">
      <a className="brand" href="https://github.com/deep-voice/narw-detector" target="_blank" rel="noreferrer"
        title="The detector's code, model and command-line tool">
        <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" aria-hidden="true">
          <path d="M3 15c2.5 0 3.2-2 5-5.5S11.5 4 14 4" />
          <path d="M3 11.5c1.6 0 2.4-1 3.4-2.6" opacity=".55" />
          <path d="M11 16h6" opacity=".55" />
          <circle cx="16" cy="4" r="1.3" fill="var(--aqua)" stroke="none" />
        </svg>
        <span>Right whale upcalls</span>
      </a>
      {source && (
        <div className="crumb">
          <button className="ib" aria-label="Previous recording" title="Previous recording ([)" onClick={() => stepRec(-1)}>
            <Chevron d="M10 3.5L5.5 8l4.5 4.5" />
          </button>
          <b className="fname" title={source.name}>{source.name.split("/").pop()}</b>
          <button className="ib" aria-label="Next recording" title="Next recording (])" onClick={() => stepRec(1)}>
            <Chevron d="M6 3.5L10.5 8 6 12.5" />
          </button>
          <span className="num" title="Every recording is shown and played at 2 kHz, as the model hears it">
            {when ? `${when.day} · ${when.time} · ` : ""}
            {source.original_sr >= 1000 ? `${+(source.original_sr / 1000).toFixed(3)} kHz` : `${source.original_sr} Hz`} → 2 kHz
            · {fmtTime(source.duration, 0)}
          </span>
        </div>
      )}
      <div className="transport" hidden={!source}>
        <button className="ib" aria-label="Previous detection" title="Previous detection (K)" onClick={() => step(-1)}>
          <svg viewBox="0 0 16 16"><path d="M3 3h1.6v10H3zM13 3v10L5.5 8z" /></svg>
        </button>
        <button className="ib play" aria-label={playing ? "Pause" : "Play"} title="Play (Space)" onClick={togglePlay} disabled={!source}>
          <svg viewBox="0 0 16 16"><path d={playing ? "M4 2.5h3v11H4zM9 2.5h3v11H9z" : "M4.5 2.5v11l9-5.5z"} /></svg>
        </button>
        <button className="ib" aria-label="Next detection" title="Next detection (J)" onClick={() => step(1)}>
          <svg viewBox="0 0 16 16"><path d="M11.4 3H13v10h-1.6zM3 3v10l7.5-5z" /></svg>
        </button>
        <div className="seg" title="Playback speed">
          {[1, 2, 4, 8].map((v) => (
            <button key={v} className={speed === v ? "on" : ""} onClick={() => setSpeed(v)}>{v}×</button>
          ))}
        </div>
        <button className={`chip${solo ? " on" : ""}`} onClick={toggleSolo} title="Play only the selected call's frequency band (S)">
          Solo band
        </button>
        <input className="gain" type="range" min={-30} max={30} step={1} value={louderDb} aria-label="Loudness"
          title={`Loudness ${louderDb > 0 ? "+" : ""}${louderDb} dB`}
          onChange={(e) => { setPlayback({ louderDb: +e.target.value }); setGain(); }} />
        <div className="clock">
          <b ref={clock}>0:00.00</b> <span>/ {fmtTime(source?.duration ?? 0)}</span>
        </div>
      </div>
      <div className="right">
        {source && <Progress />}
        {source && (
          <button className="pill" onClick={() => void exportRaven()}
            title={`Download the reviewed table, ${tableName(source.name, true)}`}>
            <svg viewBox="0 0 16 16" className="line" aria-hidden="true"><path d="M8 2.5v8M4.5 7 8 10.5 11.5 7M3 13.5h10" /></svg>
            <span className="lbl2">Reviewed table</span>
          </button>
        )}
        {source && <button className="pill" onClick={() => ui({ palette: true })}><span className="lbl">Search actions</span> <kbd>⌘K</kbd></button>}
        <button className="pill help" title="How it works, with pictures, and every key (?)"
          onClick={() => ui({ help: true })}>
          <svg viewBox="0 0 16 16" className="line" aria-hidden="true">
            <circle cx="8" cy="8" r="6.5" /><path d="M6.2 6.2a1.9 1.9 0 1 1 2.6 1.75c-.5.2-.8.6-.8 1.1v.4M8 11.6v.1" />
          </svg>
          <span>Help</span>
        </button>
        <button className="pill" aria-label="Report a bug" onClick={() => ui({ report: true })}
          title="Report a bug: a GitHub issue or an email">
          <svg viewBox="0 0 16 16" className="line" aria-hidden="true"><path d="M2.5 3.5h11v7h-6l-3 2.5v-2.5h-2z" /></svg>
          <span className="lbl">Report a bug</span>
        </button>
      </div>
    </header>
  );
});
