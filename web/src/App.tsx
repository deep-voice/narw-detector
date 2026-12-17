import { useEffect, useRef, useState } from "react";
import { addRecordings, commands, goNextUnreviewed, step, togglePlay, verdict } from "./actions";
import { filesOfDrop } from "./engine/folders";
import { useRecs } from "./engine/recordings";
import { Inspector } from "./panels/Inspector";
import { Landing } from "./panels/Landing";
import { Archive } from "./panels/Archive";
import { Help, Palette, Toast } from "./panels/Overlays";
import { Report } from "./panels/Report";
import { Recordings } from "./panels/Recordings";
import { Strip } from "./panels/Strip";
import { TopBar } from "./panels/TopBar";
import { Stage } from "./stage/Stage";
import { view } from "./stage/view";
import { flushPrefs } from "./prefs";
import { app, editBox, saveView, select, selected, ui, undo } from "./store";

function onKey(e: KeyboardEvent) {
  const mod = e.metaKey || e.ctrlKey;
  const tag = (e.target as HTMLElement).tagName;
  const typing = tag === "TEXTAREA" || (tag === "INPUT" && (e.target as HTMLInputElement).type !== "range");
  const key = e.key.toLowerCase();
  if (mod && key === "k") {
    e.preventDefault();
    return ui({ palette: true });
  }
  if (mod && key === "z" && !typing) {
    e.preventDefault();
    return undo();
  }
  if (mod || typing) return;
  const s = app();
  if (s.archive) {
    if (key === "escape") ui({ archive: false });
    return;
  }
  if (key === "escape") {
    if (s.help) ui({ help: false });
    else if (s.gallery) ui({ gallery: false });
    else if (s.sel) select(null);
    return;
  }
  const span = view.target.t1 - view.target.t0;
  const mid = (view.target.t0 + view.target.t1) / 2;
  const plain: Record<string, () => void> = {
    " ": togglePlay,
    j: () => step(1),
    k: () => step(-1),
    n: goNextUnreviewed,
    a: () => verdict("ok"),
    x: () => verdict("no"),
    arrowleft: () => view.panBy(-span * 0.25),
    arrowright: () => view.panBy(span * 0.25),
    "=": () => view.zoomAt(mid, 0.6),
    "+": () => view.zoomAt(mid, 0.6),
    "-": () => view.zoomAt(mid, 1 / 0.6),
    // Frequency zooms about the bottom of the view: the calls live low.
    arrowup: () => view.zoomFreqAt(view.target.f0, 0.7),
    arrowdown: () => view.zoomFreqAt(view.target.f0, 1 / 0.7),
    enter: () => {
      const b = selected(app());
      if (s.gallery) ui({ gallery: false });
      if (b) view.flyTo(b);
    },
    backspace: () => selected(app())?.src === "user" && verdict("no"),
    delete: () => selected(app())?.src === "user" && verdict("no"),
  };
  const fromList = commands().find((c) => c.key?.toLowerCase() === key);
  const run = plain[key] ?? fromList?.run;
  if (run) {
    e.preventDefault();
    run();
  } else if (/^[1-9]$/.test(key) && s.labels[+key - 1]) {
    const b = selected(app());
    if (b && b.src !== "ref") editBox(b, { label: s.labels[+key - 1] });
  }
}

/** Recordings dropped anywhere on the page are added; `dragging` is true while files hover. */
function useDrop() {
  const [dragging, setDragging] = useState(false);
  useEffect(() => {
    let depth = 0;
    const files = (e: DragEvent) => !!e.dataTransfer?.types.includes("Files");
    const enter = (e: DragEvent) => {
      if (!files(e)) return;
      depth++;
      setDragging(true);
    };
    const leave = (e: DragEvent) => {
      if (files(e) && --depth <= 0) setDragging(false);
    };
    const over = (e: DragEvent) => e.preventDefault();
    const drop = async (e: DragEvent) => {
      e.preventDefault();
      depth = 0;
      setDragging(false);
      if (e.dataTransfer) addRecordings(await filesOfDrop(e.dataTransfer));
    };
    window.addEventListener("dragenter", enter);
    window.addEventListener("dragleave", leave);
    window.addEventListener("dragover", over);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragenter", enter);
      window.removeEventListener("dragleave", leave);
      window.removeEventListener("dragover", over);
      window.removeEventListener("drop", drop);
    };
  }, []);
  return dragging;
}

export function App() {
  const clock = useRef<HTMLElement>(null);
  const any = useRecs((s) => s.recs.length > 0 || s.locked.length > 0);
  const dragging = useDrop();
  useEffect(() => {
    window.addEventListener("keydown", onKey);
    // Where the recording is left: kept every few seconds and when the page closes.
    const keep = window.setInterval(saveView, 3000);
    const bye = () => {
      saveView();
      flushPrefs();
    };
    window.addEventListener("pagehide", bye);
    return () => {
      window.clearInterval(keep);
      window.removeEventListener("pagehide", bye);
      window.removeEventListener("keydown", onKey);
    };
  }, []);
  if (!any) {
    return (
      <div className="shell">
        <TopBar ref={clock} />
        <Landing dragging={dragging} />
        <Help />
        <Archive />
        <Report />
        <Toast />
      </div>
    );
  }
  return (
    <div className="shell">
      <TopBar ref={clock} />
      <div className="work">
        <Recordings />
        <Stage clock={clock} />
        <Inspector />
      </div>
      <Strip />
      {dragging && <div className="dropveil"><b>Drop to add these recordings</b></div>}
      <Palette />
      <Help />
      <Archive />
      <Report />
      <Toast />
    </div>
  );
}
