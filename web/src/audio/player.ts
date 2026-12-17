// Playback. Raw samples go into Web Audio buffers at the recording's own scale; loudness is a
// gain node after them, with a soft clip so a ship passage bends instead of clipping. The gain
// puts the recording's usual second at PLAY_DBFS, whatever the recorder: a SoundTrap file sits
// near -56 dBFS and a MARU file near -32, and one fixed gain drove the louder into the clip. Speed is a
// plain playback rate, so it shifts pitch on purpose: 4x lifts a 100-200 Hz upcall into easy
// hearing.
import { api, type BoxGeom } from "../engine/api";
import { app, setPlaying, useApp } from "../store";

const CHUNK_S = 20;
const PLAY_DBFS = -6;

let ctx: AudioContext | null = null;
let gain: GainNode;
let shaper: WaveShaperNode;
let nodes: AudioBufferSourceNode[] = [];
let session = 0;
/** Audio time `from` was scheduled to sound at context time `at`, playing at `speed`. */
let clock: { from: number; at: number; speed: number; end: number } | null = null;

function ensure() {
  if (ctx) return ctx;
  ctx = new AudioContext();
  gain = ctx.createGain();
  shaper = ctx.createWaveShaper();
  const curve = new Float32Array(1024);
  for (let i = 0; i < curve.length; i++) curve[i] = Math.tanh((i / 511.5 - 1) * 2.4);
  shaper.curve = curve;
  gain.connect(shaper);
  shaper.connect(ctx.destination);
  return ctx;
}

/** Four biquads that pass only the box's band, shifted by the playback speed. */
function bandFilter(c: AudioContext, band: BoxGeom, speed: number) {
  const mk = (type: BiquadFilterType, hz: number) => {
    const f = c.createBiquadFilter();
    f.type = type;
    f.frequency.value = Math.min(c.sampleRate / 2 - 100, Math.max(20, hz * speed));
    f.Q.value = 0.9;
    return f;
  };
  const chain = [
    mk("highpass", band.f0 * 0.92), mk("highpass", band.f0 * 0.92),
    mk("lowpass", band.f1 * 1.08), mk("lowpass", band.f1 * 1.08),
  ];
  chain.reduce((a, b) => (a.connect(b), b));
  chain[chain.length - 1].connect(gain);
  return chain[0];
}

export function playTime(): number | null {
  if (!clock || !ctx) return null;
  return clock.from + (ctx.currentTime - clock.at) * clock.speed;
}

export function stop() {
  const t = playTime();
  session++;
  for (const n of nodes) {
    try {
      n.stop();
    } catch {
      /* already ended */
    }
    n.disconnect();
  }
  nodes = [];
  clock = null;
  setPlaying(false);
  return t;
}

// Opening a recording takes the open one out of the display worker, and closing it ends it: what
// plays of it stops.
useApp.subscribe((now, before) => {
  if ((now.busy && !before.busy) || (before.source && !now.source)) stop();
});

/** Play from `from` to `to` (or the end of the recording). `band` solos one frequency band. */
export async function play(from: number, to?: number, band?: BoxGeom) {
  const { source, speed, busy } = app();
  if (!source || busy) return;
  stop();
  const c = ensure();
  if (c.state === "suspended") await c.resume();
  const mine = ++session;
  const end = Math.min(to ?? source.duration, source.duration);
  setGain();
  const dest = band ? bandFilter(c, band, speed) : gain;
  setPlaying(true);
  try {
    await schedule(c, mine, source.sid, Math.max(0, from), end, speed, dest);
  } catch {
    // The recording was closed under it: nothing more of it can play.
    if (mine === session) stop();
    return;
  }
  // Nothing was there to play (from at or past the end): not playing.
  if (mine === session && !clock) stop();
}

/** Queues the span's audio chunk by chunk, each a few seconds before the last runs out. */
async function schedule(c: AudioContext, mine: number, sid: string, from: number, end: number,
                        speed: number, dest: AudioNode) {
  let when = 0;
  for (let t = from; t < end && mine === session; t += CHUNK_S) {
    const { rate, data } = await api.pcm(sid, t, Math.min(end, t + CHUNK_S));
    if (mine !== session || !data.length) return;
    const buf = c.createBuffer(1, data.length, rate);
    buf.copyToChannel(data, 0);
    const node = c.createBufferSource();
    node.buffer = buf;
    node.playbackRate.value = speed;
    node.connect(dest);
    if (!clock) {
      when = c.currentTime + 0.03;
      clock = { from: t, at: when, speed, end };
    }
    node.start(when);
    when += buf.duration / speed;
    nodes.push(node);
    // Fetch the next chunk a few seconds before this one runs out, not all at once.
    const lead = (when - c.currentTime - 4) * 1000;
    if (lead > 0) await new Promise((r) => setTimeout(r, lead));
  }
}

/** Called every frame while playing: stop at the end of the requested span. */
export function tick() {
  const t = playTime();
  if (t !== null && clock && t >= clock.end) stop();
}

/** The gain for the open recording at the chosen loudness; a silent one gets none. */
export function setGain() {
  const { source, louderDb } = app();
  if (!ctx || !source) return;
  gain.gain.value = 10 ** ((PLAY_DBFS - (source.loudness_db ?? PLAY_DBFS) + louderDb) / 20);
}
