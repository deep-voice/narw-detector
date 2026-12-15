// "Report a bug": shows what the report will say about the app, then opens it as a GitHub issue
// or an email: in Gmail, in the computer's email app, or copied for any other (engine/report.ts).
import { useState } from "react";
import { ARCHIVE_URL } from "../engine/noaa";
import { recById, recs, tauNow } from "../engine/recordings";
import { address, body, details, gmailUrl, issueUrl, mailUrl, type Info } from "../engine/report";
import { fmtTime } from "../lib/geometry";
import { app, toast, ui, useApp } from "../store";

/** A recording from this computer is not named: a GitHub issue is public. */
function infoNow(): Info {
  const s = recs();
  const done = s.recs.filter((r) => r.state === "done").length;
  const failed = s.recs.filter((r) => r.state === "failed").length;
  const archived = s.recs.filter((r) => r.archived).length;
  const source = app().source;
  const rec = source && recById(source.sid);
  const where = rec?.archived ? `${ARCHIVE_URL}${rec.archived.name}` : "a recording from this computer";
  return {
    version: __COMMIT__,
    browser: navigator.userAgent,
    threads: self.crossOriginIsolated ? "multi-threaded" : "one thread",
    model: s.model === "failed" ? `failed: ${s.modelError}` : s.model,
    recordings: `${s.recs.length} (${done} scanned, ${failed} failed; ${archived} from NOAA's archive)`,
    open: source && `${where} (${source.original_sr / 1000} kHz, ${fmtTime(source.duration, 0)})`,
    threshold: tauNow(),
  };
}

const copy = (text: string, what: string) =>
  void navigator.clipboard.writeText(text).then(() => toast(`Copied ${what}`), () => toast(`Could not copy ${what}`));

export function Report() {
  const open = useApp((s) => s.report);
  if (!open) return null;
  return <Sheet />;
}

function Sheet() {
  const [email, setEmail] = useState(false);
  const info = infoNow();
  const close = () => ui({ report: false });
  return (
    <div className="veil" onClick={(e) => e.target === e.currentTarget && close()}
      onKeyDown={(e) => e.key === "Escape" && close()}>
      <div className="sheet report">
        <div className="howto">
          <h2>Report a bug</h2>
          <p>Say what you did and what went wrong. These details from the app go with it, and you can
            edit them before you send.</p>
        </div>
        <pre className="rdetails">{details(info)}</pre>
        <div className="afoot">
          <button className="btn primary" autoFocus onClick={() => { window.open(issueUrl(info), "_blank", "noopener"); close(); }}>
            Open a GitHub issue
          </button>
          <button className={`btn${email ? " on" : ""}`} onClick={() => setEmail(true)}>Email instead</button>
          <span className="note">GitHub issues are public and need a GitHub account.</span>
        </div>
        {email && (
          <div className="afoot remail">
            <a className="btn" href={gmailUrl(info)} target="_blank" rel="noopener">Gmail</a>
            <a className="btn" href={mailUrl(info)}>Email app</a>
            <span className="note">
              Or send it from any email to <b className="raddr">{address()}</b>{" "}
              <button className="link" onClick={() => copy(address(), "the address")}>Copy the address</button>{" · "}
              <button className="link" onClick={() => copy(body(info), "the report")}>Copy the report</button>
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
