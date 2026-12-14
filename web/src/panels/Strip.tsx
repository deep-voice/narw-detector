import { useEffect, useRef, useState } from "react";
import { Card } from "../stage/Stage";
import { boxesOf, listedOf, ui, useApp } from "../store";

const STEP = 99; // card width + gap

/** The filmstrip. Only the cards in view are mounted, so a file with thousands of detections is fine. */
export function Strip() {
  const listed = useApp(listedOf);
  const boxes = useApp(boxesOf);
  const filter = useApp((s) => s.filter);
  const gallery = useApp((s) => s.gallery);
  const sel = useApp((s) => s.sel);
  const job = useApp((s) => s.job);
  const hasRun = useApp((s) => s.runs.length > 0);
  const hasRef = useApp((s) => s.models.some((m) => m.reference));
  const source = useApp((s) => s.source);
  const ref = useRef<HTMLDivElement>(null);
  const [scroll, setScroll] = useState({ left: 0, width: 1200 });

  useEffect(() => {
    const el = ref.current!;
    const sync = () => setScroll({ left: el.scrollLeft, width: el.clientWidth });
    sync();
    const ro = new ResizeObserver(sync);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Keep the selected card in view.
  useEffect(() => {
    const el = ref.current!;
    const i = listed.findIndex((b) => b.id === sel);
    if (i < 0) return;
    const x = i * STEP;
    if (x < el.scrollLeft || x + STEP > el.scrollLeft + el.clientWidth) el.scrollLeft = x - el.clientWidth / 2;
  }, [sel, listed]);

  const first = Math.max(0, Math.floor(scroll.left / STEP) - 2);
  const last = Math.min(listed.length, first + Math.ceil(scroll.width / STEP) + 4);
  const below = boxes.filter((b) => b.below).length;
  const note = !source
    ? ""
    : job
      ? `Scanning ${Math.round(job.progress * 100)}%`
      : !hasRun
        ? "The detector has not scanned this recording yet."
        : `${listed.length - (filter === "all" ? below : 0)} shown${below ? ` · ${below} below threshold` : ""}`;
  return (
    <footer className="strip">
      <div className="striphead">
        <b>Detections</b>
        <span>{note}</span>
        <span className="sp" />
        <div className="seg">
          {(hasRef ? (["all", "new", "dis"] as const) : (["all", "new"] as const)).map((f) => (
            <button key={f} className={filter === f ? "on" : ""} onClick={() => ui({ filter: f })}>
              {f === "all" ? "All" : f === "new" ? "Unreviewed" : "Disagreements"}
            </button>
          ))}
        </div>
        <button className={`chip${gallery ? " on" : ""}`} onClick={() => ui({ gallery: !gallery })}>
          Contact sheet <kbd>G</kbd>
        </button>
      </div>
      <div className="film" ref={ref} onScroll={(e) => setScroll({ left: e.currentTarget.scrollLeft, width: e.currentTarget.clientWidth })}>
        <div style={{ width: listed.length * STEP }}>
          {listed.slice(first, last).map((b, k) => (
            <div key={b.id} style={{ position: "absolute", left: (first + k) * STEP, width: 92 }}>
              <Card box={b} w={92} h={58} />
            </div>
          ))}
        </div>
      </div>
    </footer>
  );
}
