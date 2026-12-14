// The page before any recording is added: what the app does, and a place to drop recordings.
import { pickFiles } from "../actions";
import { ModelStatus } from "./Recordings";

/** A stylised upcall over noise, for the drop zone. */
function Upcall() {
  return (
    <svg className="art" viewBox="0 0 240 90" aria-hidden="true">
      <defs>
        <linearGradient id="call" x1="0" x2="1">
          <stop offset="0" stopColor="#fcfdbf" stopOpacity=".15" />
          <stop offset=".35" stopColor="#fe9f6d" />
          <stop offset="1" stopColor="#fcfdbf" />
        </linearGradient>
      </defs>
      {Array.from({ length: 60 }, (_, i) => (
        <rect key={i} x={i * 4} y={78 - ((i * 37) % 11)} width="3" height={4 + ((i * 53) % 7)} rx="1" fill="#3b0f70" opacity=".8" />
      ))}
      <path d="M70 70 C 105 68, 130 52, 168 22" stroke="url(#call)" strokeWidth="6" strokeLinecap="round" fill="none" />
      <path d="M70 70 C 105 68, 130 52, 168 22" stroke="#fe9f6d" strokeWidth="14" strokeLinecap="round" fill="none" opacity=".12" />
    </svg>
  );
}

export function Landing({ dragging }: { dragging: boolean }) {
  return (
    <main className="landing">
      <div className="lcard">
        <div className="lhead">
          <h1>Find right whale upcalls in your recordings</h1>
          <p>
            A detector for North Atlantic right whale upcalls. Add recordings and it lists the calls it finds,
            draws each recording as a spectrogram you can scroll, zoom and play, and lets you review every
            detection from the keyboard.
          </p>
        </div>
        <div className={`drop${dragging ? " on" : ""}`}>
          <Upcall />
          <b>Drop recordings or a folder here</b>
          <span>WAV, FLAC or AIFF, at any sample rate</span>
          <div className="rowx">
            <button className="btn primary" onClick={() => pickFiles()}>Choose recordings</button>
            <button className="btn" onClick={() => pickFiles(true)}>Choose a folder</button>
          </div>
        </div>
        <ul className="facts">
          <li><b>Private.</b> The recordings never leave this computer: the model runs in this browser tab.</li>
          <li><b>As the model hears it.</b> Every recording is resampled to 2 kHz, so the spectrogram shows 0–1 kHz.</li>
          <li><b>Raven tables.</b> One selection table per recording, the same as the <code>narw-detect</code> command writes.</li>
        </ul>
        <ModelStatus />
      </div>
    </main>
  );
}
