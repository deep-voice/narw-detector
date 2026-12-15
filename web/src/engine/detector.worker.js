// The detector's worker: loads the model once, then finds the upcalls in one recording at a time,
// off the page's main thread.
//
// Messages in: {type: "init", base} (the URL of the model folder), then {type: "scan", id, file,
// keep2k, original}: with keep2k, `done` carries the recording at 2 kHz too (audio2k); `original`
// ({format, channel}) is the recording's own, when the file is its 2 kHz copy.
// Out: {type: "ready", config} or {type: "failed", message} once the model is loaded or cannot
// be, and per recording {id, type: "progress", done, total}, then {id, type: "done", events,
// trace, table, format, calls, duration} or {id, type: "error", message}. `events` are every
// merged event at or above the event floor (the viewer's threshold slider goes below tau); `table`
// is narw-detect's selection table, the events at or above tau; `format` is Raven Workbench's
// description of the file's audio, for its .raventable; `trace` is the frame probabilities on a
// regular grid, the highest where windows overlap.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";

import { detections, scanRecording, selectionTable } from "./pipeline.js";

// With cross-origin isolation (public/sw.js), ONNX Runtime picks its thread count (4 on a
// 12-core Mac: the model 2.5x faster than on one thread; 8 threads were no faster).
ort.env.wasm.numThreads = self.crossOriginIsolated ? 0 : 1;

let config;
let session;
let ready;

async function load(base) {
  config = await (await fetch(new URL("narw_upcall.json", base))).json();
  session = await ort.InferenceSession.create(new URL("narw_upcall.onnx", base).href,
                                              { executionProviders: ["wasm"] });
}

/** Frame probabilities on a grid of one frame's average length, from t = 0. */
function traceOf(n2k) {
  const frames = config.frame_start_s.length;
  const dt = (config.frame_end_s[frames - 1] - config.frame_start_s[0]) / frames;
  const values = new Float32Array(Math.ceil(n2k / config.sample_rate / dt) + 1);
  const centres = config.frame_start_s.map((t0, k) => (t0 + config.frame_end_s[k]) / 2);
  return {
    dt,
    add(start, probs) {
      for (let k = 0; k < probs.length; k++) {
        const i = Math.round((start + centres[k]) / dt);
        if (i < values.length && probs[k] > values[i]) values[i] = probs[k];
      }
    },
    values,
  };
}

async function scan(id, file, keep2k, original) {
  await ready;
  let trace = null;
  let window = 0;
  const runWindow = async (wav) => {
    const probs = (await session.run({ wav: new ort.Tensor("float32", wav, [1, wav.length]) })).probs.data;
    trace.add(window++ * config.hop_s, probs);
    return probs;
  };
  const scanned = await scanRecording(file, config, runWindow,
    (done, total) => postMessage({ id, type: "progress", done, total }),
    (n2k) => { trace = traceOf(n2k); }, keep2k);
  const { events, samples2k, audio2k } = scanned;
  const { format, channel } = original ?? scanned;
  const calls = detections(events, config.tau);
  postMessage({
    id, type: "done", events, calls: calls.length, table: selectionTable(calls, config, channel), format, channel,
    duration: samples2k / config.sample_rate, audio2k,
    trace: { dt: trace.dt, values: Array.from(trace.values, (v) => Math.round(v * 1000) / 1000) },
  }, audio2k ? [audio2k.buffer] : []);
}

onmessage = async ({ data }) => {
  if (data.type === "init") {
    ready = load(data.base);
    ready.then(() => postMessage({ type: "ready", config }),
               (e) => postMessage({ type: "failed", message: String(e?.message ?? e) }));
    return;
  }
  try {
    await scan(data.id, data.file, data.keep2k, data.original);
  } catch (e) {
    postMessage({ id: data.id, type: "error", message: String(e?.message ?? e) });
  }
};
