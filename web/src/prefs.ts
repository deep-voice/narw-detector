// Preferences, kept in this browser. Loaded once before the app starts (main.tsx); saved a moment
// after each change.
import { api } from "./engine/api";
import type { SpecParams } from "./lib/geometry";

/** Where a recording was left: seconds and Hz on screen. */
export type ViewRange = [t0: number, t1: number, f0: number, f1: number];

export interface Prefs {
  nfft: number;
  overlap: number;
  window: SpecParams["window"];
  pad: number;
  cmap: string;
  /** Playback speed. (Saved as `speed` when it was 4 by default; that one is not read.) */
  playSpeed: number;
  /** Playback loudness, in dB above where each recording is put (player.ts). */
  louderDb: number;
  /** Where each recently opened recording was left, oldest first. */
  views: Record<string, ViewRange>;
  /** The labels offered for a box, in order: keys 1-9 pick the first nine. */
  labels: string[];
}

const VIEWS_KEPT = 50;
const defaults: Prefs = {
  nfft: 512, overlap: 0.875, window: "hann", pad: 2, cmap: "magma", playSpeed: 2, louderDb: 0, views: {},
  labels: ["upcall", "possible", "humpback", "fin", "gunshot", "noise"],
};

export const prefs: Prefs = { ...defaults };

export async function loadPrefs() {
  try {
    Object.assign(prefs, await api.prefs());
  } catch {
    /* unreadable: the defaults */
  }
}

let timer = 0;
export function savePrefs(patch: Partial<Prefs>) {
  Object.assign(prefs, patch);
  clearTimeout(timer);
  timer = window.setTimeout(() => void api.savePrefs(prefs).catch(() => {}), 400);
}

/** Save now, as the page closes. */
export function flushPrefs() {
  clearTimeout(timer);
  void api.savePrefs(prefs);
}

export function rememberView(url: string, range: ViewRange) {
  const views = { ...prefs.views };
  delete views[url]; // re-inserted last: the most recent
  views[url] = range;
  for (const old of Object.keys(views).slice(0, -VIEWS_KEPT)) delete views[old];
  savePrefs({ views });
}
