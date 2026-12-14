// The web app's worker: loads the model once, then finds the upcalls in one recording at a time,
// off the page's main thread. Messages in: {id, file}. Messages out: {type: "ready"},
// {type: "failed", message} if the model cannot load, and per recording
// {id, type: "progress", done, total}, {id, type: "done", calls, table} or
// {id, type: "error", message}.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";

import { detections, scanRecording, selectionTable } from "./pipeline.js";

let config;
let session;

const ready = (async () => {
  config = await (await fetch("model/narw_upcall.json")).json();
  session = await ort.InferenceSession.create("model/narw_upcall.onnx",
                                              { executionProviders: ["wasm"] });
})();

ready.then(() => postMessage({ type: "ready", tau: config.tau }),
           (e) => postMessage({ type: "failed", message: String(e?.message ?? e) }));

async function runWindow(wav) {
  const out = await session.run({ wav: new ort.Tensor("float32", wav, [1, wav.length]) });
  return out.probs.data;
}

onmessage = async ({ data: { id, file } }) => {
  try {
    await ready;
    const { events } = await scanRecording(
      file, config, runWindow, (done, total) => postMessage({ id, type: "progress", done, total }));
    const calls = detections(events, config.tau);
    postMessage({ id, type: "done", calls: calls.length, table: selectionTable(calls, config) });
  } catch (e) {
    postMessage({ id, type: "error", message: String(e?.message ?? e) });
  }
};
