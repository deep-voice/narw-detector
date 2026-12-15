// Decodes one audio file with web/src/engine/pipeline.js's reader, for tests/test_web.py:
//
//     node web/tests/decode.mjs RECORDING OUT.f32
//
// Writes the channel it reads (the first with sound) at the file's own sample rate, raw float32.
import { openAsBlob, writeFileSync } from "node:fs";

import { openAudio } from "../src/engine/pipeline.js";

const [path, out] = process.argv.slice(2);
const audio = await openAudio(await openAsBlob(path));
const step = 1 << 20;
const samples = new Float32Array(audio.frames);
for (let lo = 0; lo < audio.frames; lo += step) {
  samples.set(await audio.read(lo, Math.min(lo + step, audio.frames)), lo);
}
writeFileSync(out, Buffer.from(samples.buffer));
