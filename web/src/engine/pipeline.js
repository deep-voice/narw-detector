// The detector's pipeline for the web app, as narw-detect runs it. The model is passed in
// (runWindow), so this module runs the same in a browser worker and in Node (tests/test_web.py).
//
// Each part follows its Python counterpart in src/narw_detector/:
//   openAudio (and flac.js)       audio.py read_2k: the first channel with sound of a WAV, FLAC or AIFF
//                                 file, as soundfile reads it
//   Resampler                     audio.py resample: scipy.signal.resample_poly to 2 kHz
//   windowStarts, scanRecording   scan.py: 60 s windows at a 30 s hop, the last one zero-padded
//   windowEvents, merge           events.py: runs of frames above the floor, merged across windows
//   selectionTable                raven.py write_selection_table, character for character
//   workbenchFormat, workbenchTable  raven.py workbench_format, workbench_table, value for value
//
// A recording is read in 30 s blocks of 2 kHz output, so memory stays small however long it is.

import { openFlac } from "./flac.js";

const TARGET_RATE = 2000;

// ---------------------------------------------------------------- WAV and AIFF

function fourcc(view, at) {
  return String.fromCharCode(view.getUint8(at), view.getUint8(at + 1), view.getUint8(at + 2),
                             view.getUint8(at + 3));
}

async function bytesOf(blob, start, n) {
  return new DataView(await blob.slice(start, start + n).arrayBuffer());
}

/** The layout of a WAV file: {encoding, bits, little, channels, sampleRate, blockAlign,
 *  dataOffset, frames}. */
async function readWavHeader(blob) {
  let at = 12;
  let fmt = null;
  while (at + 8 <= blob.size) {
    const chunk = await bytesOf(blob, at, 8);
    const id = fourcc(chunk, 0);
    const size = chunk.getUint32(4, true);
    if (id === "fmt ") fmt = await bytesOf(blob, at + 8, size);
    if (id === "data") {
      if (!fmt) throw new Error("the WAV file has no format chunk before its data");
      // A recording cut off while it was written can claim more data than the file holds.
      return layout(fmt, at + 8, Math.min(size, blob.size - at - 8));
    }
    at += 8 + size + (size % 2);
  }
  throw new Error("the WAV file has no data chunk");
}

function layout(fmt, dataOffset, dataBytes) {
  let format = fmt.getUint16(0, true);
  if (format === 0xfffe) format = fmt.getUint16(24, true);       // WAVE_FORMAT_EXTENSIBLE
  const channels = fmt.getUint16(2, true);
  const sampleRate = fmt.getUint32(4, true);
  const blockAlign = fmt.getUint16(12, true);
  const bits = fmt.getUint16(14, true);
  // 8-bit WAV samples are unsigned; wider ones are signed.
  const encoding = format === 1 && bits === 8 ? "uint"
    : format === 1 && [16, 24, 32].includes(bits) ? "int"
    : format === 3 && [32, 64].includes(bits) ? "float" : null;
  if (!encoding) throw new Error(`unsupported WAV encoding (format ${format}, ${bits}-bit)`);
  if (sampleRate % 1 || sampleRate < 1) throw new Error(`bad sample rate ${sampleRate}`);
  return { encoding, bits, little: true, channels, sampleRate, blockAlign, dataOffset,
           frames: Math.floor(dataBytes / blockAlign) };
}

/** An IEEE 754 80-bit extended float (AIFF's sample rate), big-endian. */
function extended(view, at) {
  const top = view.getUint16(at, false);
  const mantissa = view.getUint32(at + 2, false) * 2 ** 32 + view.getUint32(at + 6, false);
  return (top & 0x8000 ? -1 : 1) * mantissa * 2 ** ((top & 0x7fff) - 16383 - 63);
}

/** AIFF-C compression types that hold plain samples: big-endian integers, little-endian
 *  integers, big-endian floats. */
const AIFC = { NONE: "int", twos: "int", sowt: "int", fl32: "float", FL32: "float", fl64: "float",
               FL64: "float" };

/** The layout of an AIFF or AIFF-C file, as readWavHeader gives a WAV file's. */
async function readAiffHeader(blob) {
  const aifc = fourcc(await bytesOf(blob, 8, 4), 0) === "AIFC";
  let at = 12;
  let comm = null;
  while (at + 8 <= blob.size) {
    const chunk = await bytesOf(blob, at, 8);
    const id = fourcc(chunk, 0);
    const size = chunk.getUint32(4, false);
    if (id === "COMM") comm = await bytesOf(blob, at + 8, size);
    if (id === "SSND") {
      if (!comm) throw new Error("the AIFF file has no COMM chunk before its sound data");
      const offset = (await bytesOf(blob, at + 8, 4)).getUint32(0, false);
      const dataOffset = at + 16 + offset;
      // As for WAV: a recording cut off while it was written can claim more than the file holds.
      const bytes = Math.min(size - 8 - offset, blob.size - dataOffset);
      return aiffLayout(comm, aifc, dataOffset, bytes);
    }
    at += 8 + size + (size % 2);
  }
  throw new Error("the AIFF file has no sound data chunk");
}

function aiffLayout(comm, aifc, dataOffset, dataBytes) {
  const channels = comm.getUint16(0, false);
  const declared = comm.getUint32(2, false);
  // Samples narrower than a whole number of bytes are stored left-justified in the next size up.
  const bits = Math.ceil(comm.getUint16(6, false) / 8) * 8;
  const sampleRate = extended(comm, 8);
  const compression = aifc ? fourcc(comm, 18) : "NONE";
  const encoding = AIFC[compression];
  if (!encoding || !(encoding === "int" ? [8, 16, 24, 32] : [32, 64]).includes(bits)) {
    throw new Error(`unsupported AIFF encoding (${compression}, ${bits}-bit)`);
  }
  if (sampleRate % 1 || sampleRate < 1) throw new Error(`bad sample rate ${sampleRate}`);
  const blockAlign = channels * bits / 8;
  return { encoding, bits, little: compression === "sowt", channels, sampleRate, blockAlign,
           dataOffset, frames: Math.min(declared, Math.floor(dataBytes / blockAlign)) };
}

/** (DataView, frame index) -> channel c's sample as a float32 value, scaled as soundfile's
 *  float32 read scales it (libsndfile's normalisation). */
function channelReader({ encoding, bits, little, blockAlign }, c) {
  const at = (i) => i * blockAlign + c * (bits / 8);
  if (encoding === "float") {
    return bits === 32 ? (v, i) => v.getFloat32(at(i), little)
      : (v, i) => Math.fround(v.getFloat64(at(i), little));
  }
  if (encoding === "uint") return (v, i) => (v.getUint8(at(i)) - 128) / 128;
  switch (bits) {
    case 8: return (v, i) => v.getInt8(at(i)) / 128;
    case 16: return (v, i) => v.getInt16(at(i), little) / 32768;
    case 24: return little
      ? (v, i) => {
        const p = at(i);
        return (v.getUint8(p) | (v.getUint8(p + 1) << 8) | (v.getInt8(p + 2) << 16)) / 8388608;
      }
      : (v, i) => {
        const p = at(i);
        return ((v.getInt8(p) << 16) | (v.getUint8(p + 1) << 8) | v.getUint8(p + 2)) / 8388608;
      };
    default: return (v, i) => Math.fround(v.getInt32(at(i), little)) / 2147483648;
  }
}

/** Which channels' samples change, seen block by block. Once the first channel changes it is
 *  the one read, so most files are looked at no further than their first block; a file whose
 *  first channel is constant is looked at to its end. */
class Changes {
  constructor(channels) {
    this.first = new Array(channels).fill(null);
    this.changed = new Array(channels).fill(false);
  }

  /** n samples of channel c, by at(i). */
  see(c, at, n) {
    if (this.changed[c] || n === 0) return;
    if (this.first[c] === null) this.first[c] = at(0);
    for (let i = 0; i < n; i++) {
      if (at(i) !== this.first[c]) {
        this.changed[c] = true;
        return;
      }
    }
  }

  get settled() { return this.changed[0]; }

  /** audio.py sounding_channel: the first channel that changes, 0 when none does. */
  get channel() { return Math.max(0, this.changed.indexOf(true)); }
}

const LOOK_BYTES = 1 << 22;

async function soundingWavChannel(blob, header) {
  const changes = new Changes(header.channels);
  const readers = Array.from({ length: header.channels }, (_, c) => channelReader(header, c));
  const step = Math.max(1, Math.floor(LOOK_BYTES / header.blockAlign));
  for (let lo = 0; lo < header.frames && !changes.settled; lo += step) {
    const n = Math.min(step, header.frames - lo);
    const view = await bytesOf(blob, header.dataOffset + lo * header.blockAlign, n * header.blockAlign);
    readers.forEach((read, c) => changes.see(c, (i) => read(view, i), n));
  }
  return changes.channel;
}

async function soundingFlacChannel(blob) {
  const probe = await openFlac(blob);
  const changes = new Changes(probe.channels);
  await probe.eachFrame((c, samples, n) => changes.see(c, (i) => samples[i], n), () => changes.settled);
  return changes.channel;
}

/** Frames [lo, hi) of the channel read, as float32 values in a Float64Array. */
async function readFrames(blob, header, read, lo, hi) {
  const out = new Float64Array(hi - lo);
  if (hi <= lo) return out;
  const view = await bytesOf(blob, header.dataOffset + lo * header.blockAlign,
                             (hi - lo) * header.blockAlign);
  for (let i = 0; i < out.length; i++) out[i] = read(view, i);
  return out;
}

/** A WAV, FLAC or AIFF file's reader: {sampleRate, frames, format, channel, read(lo, hi)}, where
 *  format is {type: "WAV" | "FLAC" | "AIFF", encoding: "int" | "uint" | "float", bits, channels},
 *  channel (from 0) is the first channel with sound (audio.py sounding_channel), and read
 *  resolves to its frames [lo, hi) as float32 values in a Float64Array. */
export async function openAudio(blob) {
  const head = await bytesOf(blob, 0, 12);
  const magic = head.byteLength === 12 ? fourcc(head, 0) + fourcc(head, 8) : "";
  if (magic.startsWith("fLaC")) {
    const flac = await openFlac(blob);
    // libsndfile reads 12-bit FLAC as 16-bit and 20-bit as 24-bit.
    flac.format = { type: "FLAC", encoding: "int", bits: Math.ceil(flac.depth / 8) * 8,
                    channels: flac.channels };
    if (flac.channels > 1) flac.channel = await soundingFlacChannel(blob);
    return flac;
  }
  const wav = magic === "RIFFWAVE";
  if (!wav && magic !== "FORMAIFF" && magic !== "FORMAIFC") {
    throw new Error("not a WAV, FLAC or AIFF file");
  }
  const header = wav ? await readWavHeader(blob) : await readAiffHeader(blob);
  const channel = header.channels > 1 ? await soundingWavChannel(blob, header) : 0;
  const read = channelReader(header, channel);
  const { encoding, bits, channels } = header;
  return { sampleRate: header.sampleRate, frames: header.frames,
           format: { type: wav ? "WAV" : "AIFF", encoding, bits, channels }, channel,
           read: (lo, hi) => readFrames(blob, header, read, lo, hi) };
}

// ---------------------------------------------------------------- resampling

function gcd(a, b) { return b ? gcd(b, a % b) : a; }

/** The modified Bessel function I0, by its power series. */
function besselI0(x) {
  const q = (x / 2) ** 2;
  let term = 1;
  let sum = 1;
  for (let k = 1; term > sum * 1e-17; k++) {
    term *= q / (k * k);
    sum += term;
  }
  return sum;
}

/** scipy.signal.firwin(n, cutoff, window=("kaiser", beta)): a low-pass FIR filter with unit gain
 *  at 0 Hz; cutoff is relative to the Nyquist frequency. */
export function firwinKaiser(n, cutoff, beta = 5.0) {
  const alpha = (n - 1) / 2;
  const i0Beta = besselI0(beta);
  const h = new Float64Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const x = cutoff * (i - alpha);
    const sinc = x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
    const r = (i - alpha) / alpha;
    h[i] = cutoff * sinc * (besselI0(beta * Math.sqrt(1 - r * r)) / i0Beta);
    sum += h[i];
  }
  for (let i = 0; i < n; i++) h[i] /= sum;
  return h;
}

/** scipy.signal.resample_poly(x, up, down) from sampleRate to targetRate (2 kHz, the model's
 *  rate, unless asked), for a signal of nIn samples, one block of output at a time. Output
 *  sample j is the filter applied at input position (j + remove) * down - pre, divided by up:
 *  the alignment resample_poly uses. */
export class Resampler {
  constructor(nIn, sampleRate, targetRate = TARGET_RATE) {
    const g = gcd(targetRate, sampleRate);
    this.up = targetRate / g;
    this.down = sampleRate / g;
    this.nIn = nIn;
    this.nOut = Math.ceil((nIn * this.up) / this.down);
    const maxRate = Math.max(this.up, this.down);
    const halfLen = 10 * maxRate;
    this.h = firwinKaiser(2 * halfLen + 1, 1 / maxRate).map((v) => v * this.up);
    this.pre = this.down - (halfLen % this.down);
    this.remove = Math.floor((halfLen + this.pre) / this.down);
  }

  /** Where output sample j sits on the upsampled input, before the filter is applied. */
  position(j) { return (j + this.remove) * this.down - this.pre; }

  /** The input samples [lo, hi) that outputs [j0, j1) read. */
  inputSpan(j0, j1) {
    const taps = this.h.length;
    return [Math.max(0, Math.ceil((this.position(j0) - (taps - 1)) / this.up)),
            Math.min(this.nIn, Math.floor(this.position(j1 - 1) / this.up) + 1)];
  }

  /** Outputs [j0, j1), from x = the input samples starting at lo. */
  run(x, lo, j0, j1) {
    const { h, up } = this;
    const out = new Float32Array(j1 - j0);
    for (let j = j0; j < j1; j++) {
      const t = this.position(j);
      const iHi = Math.min(this.nIn - 1, Math.floor(t / up));
      const iLo = Math.max(0, Math.ceil((t - (h.length - 1)) / up));
      let acc = 0;
      for (let i = iHi; i >= iLo; i--) acc += x[i - lo] * h[t - i * up];
      out[j - j0] = acc;
    }
    return out;
  }
}

/** A recording at 2 kHz, read in blocks of `size` samples, in order; past its end the blocks
 *  are zeros. */
export class Source2k {
  static async open(blob, blockSize) {
    return new Source2k(await openAudio(blob), blockSize);
  }

  constructor(audio, blockSize) {
    this.audio = audio;
    this.size = blockSize;
    this.resampler = audio.sampleRate === TARGET_RATE ? null
      : new Resampler(audio.frames, audio.sampleRate);
    this.length = this.resampler ? this.resampler.nOut : audio.frames;
  }

  async block(b) {
    const out = new Float32Array(this.size);
    const j0 = b * this.size;
    const j1 = Math.min(j0 + this.size, this.length);
    if (j1 <= j0) return out;
    if (!this.resampler) {
      out.set(await this.audio.read(j0, j1));
      return out;
    }
    const [lo, hi] = this.resampler.inputSpan(j0, j1);
    const x = await this.audio.read(lo, hi);
    out.set(this.resampler.run(x, lo, j0, j1));
    return out;
  }
}

// ---------------------------------------------------------------- scanning and decoding

/** scan.window_starts: 0, hop, 2 hop, ... up to the last start that still covers the end. */
export function windowStarts(n2k, cfg) {
  const stop = Math.max(n2k / cfg.sample_rate - cfg.window_s, 0) + cfg.hop_s;
  return Array.from({ length: Math.ceil(stop / cfg.hop_s) }, (_, i) => i * cfg.hop_s);
}

/** events.window_events: runs of at least min_frames frames above the floor ->
 *  [start s, end s, highest probability], in seconds from the window's start. */
export function windowEvents(probs, cfg) {
  const floor = Math.fround(cfg.event_floor);    // numpy compares float32 frames in float32
  const events = [];
  let i = 0;
  while (i < probs.length) {
    if (!(probs[i] > floor)) { i++; continue; }
    let j = i;
    let peak = 0;
    while (j < probs.length && probs[j] > floor) peak = Math.max(peak, probs[j++]);
    if (j - i >= cfg.min_frames) events.push([cfg.frame_start_s[i], cfg.frame_end_s[j - 1], peak]);
    i = j;
  }
  return events;
}

/** events.merge: overlapping events joined, keeping the highest confidence. */
export function merge(events) {
  const sorted = [...events].sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  const out = [];
  for (const [t0, t1, c] of sorted) {
    const last = out[out.length - 1];
    if (last && t0 <= last[1]) {
      last[1] = Math.max(last[1], t1);
      last[2] = Math.max(last[2], c);
    } else {
      out.push([t0, t1, c]);
    }
  }
  return out;
}

/** One recording's merged events, every one at or above the floor (scan.scan_events).
 *  runWindow(Float32Array of one window) resolves to its frame probabilities, and is called on
 *  the windows in order; onOpen(samples at 2 kHz) is called once the file is open, and
 *  onProgress(windows done, windows in all) after each window. With keep2k, the recording at
 *  2 kHz comes back too, as `audio2k`. */
export async function scanRecording(blob, cfg, runWindow, onProgress = () => {},
                                    onOpen = () => {}, keep2k = false) {
  const hop = Math.round(cfg.hop_s * cfg.sample_rate);
  if (Math.round(cfg.window_s * cfg.sample_rate) !== 2 * hop) {
    throw new Error("the scan assumes a window of two hops");
  }
  const source = await Source2k.open(blob, hop);
  onOpen(source.length);
  const starts = windowStarts(source.length, cfg);
  const events = [];
  const audio2k = keep2k ? new Float32Array(source.length) : null;
  const read = async (b) => {
    const block = await source.block(b);
    if (audio2k && b * hop < source.length) {
      audio2k.set(block.subarray(0, Math.min(hop, source.length - b * hop)), b * hop);
    }
    return block;
  };
  let prev = await read(0);
  for (let w = 0; w < starts.length; w++) {
    const next = await read(w + 1);
    const win = new Float32Array(2 * hop);
    win.set(prev, 0);
    win.set(next, hop);
    for (const [a, b, c] of windowEvents(await runWindow(win), cfg)) {
      events.push([starts[w] + a, starts[w] + b, c]);
    }
    prev = next;
    onProgress(w + 1, starts.length);
  }
  return { events: merge(events), sampleRate: source.audio.sampleRate, samples2k: source.length,
           format: workbenchFormat(source.audio), channel: source.audio.channel + 1, audio2k };
}

/** scan.detections: the merged events whose confidence reaches tau. */
export function detections(events, tau) {
  return events.filter((e) => e[2] >= tau);
}

// ---------------------------------------------------------------- the Raven table

/** Python's round(x, digits): the exact binary value, rounded half to even. */
export function pyRound(x, digits) {
  if (x < 0) return -pyRound(-x, digits);
  const [whole, frac] = x.toFixed(100).split(".");
  const kept = frac.slice(0, digits);
  const rest = frac.slice(digits).replace(/0+$/, "");
  const last = Number(kept.slice(-1) || whole.slice(-1));
  const up = rest > "5" || (rest === "5" && last % 2 === 1);
  const value = Number(`${whole}.${kept || "0"}`);
  return up ? Number((value + 10 ** -digits).toFixed(digits)) : value;
}

/** Python's repr of a float, for the numbers a table holds (no exponents). */
export function pyRepr(v) {
  const s = String(v);
  return /[.e]/.test(s) ? s : `${s}.0`;
}

const TABLE_COLUMNS = ["Selection", "View", "Channel", "Begin Time (s)", "End Time (s)",
                       "Low Freq (Hz)", "High Freq (Hz)", "Confidence"];

/** raven.write_selection_table's text: one selection per detection, tab-separated. */
export function selectionTable(calls, cfg, channel) {
  const rows = calls.map(([t0, t1, c], i) => [
    i + 1, "Spectrogram 1", channel, pyRepr(pyRound(t0, 4)), pyRepr(pyRound(t1, 4)),
    pyRepr(cfg.low_hz), pyRepr(cfg.high_hz), pyRepr(pyRound(c, 4)),
  ].join("\t"));
  return [TABLE_COLUMNS.join("\t"), ...rows].join("\n") + "\n";
}

// ---------------------------------------------------------------- Raven Workbench tables

const EPOCH = "1970-01-01T00:00:00Z";
const WORKBENCH_TYPES = { WAV: "Microsoft WAV format (little endian).", FLAC: "FLAC lossless file format",
                          AIFF: "Apple/SGI AIFF format (big endian)." };

const duration = (frames, rate) => ({ seconds: Math.floor(frames / rate),
                                      nanos: Math.floor((frames % rate) * 1e9 / rate + 0.5) });
const ns = (seconds) => Math.floor(Number(seconds) * 1e9 + 0.5);

/** raven.workbench_format: Raven Workbench's description of an opened file's audio. */
export function workbenchFormat({ sampleRate, frames, format: f }) {
  const encoding = f.encoding === "float" ? `${f.bits} bit float data`
    : f.encoding === "uint" ? "Unsigned 8 bit data (WAV and RAW only)" : `Signed ${f.bits} bit data`;
  return { sampleLength: frames, numChannels: f.channels, type: WORKBENCH_TYPES[f.type], encoding,
           sampleRate, sampleSizeInBits: f.bits, duration: duration(frames, sampleRate), scaleFactor: 1 };
}

/** raven.workbench_table: a selection table's text -> the same selections as a Raven Workbench
 *  event table (.raventable, JSON text) over the one recording at path, whose audio Raven
 *  describes as format (workbenchFormat). The columns after High Freq (Hz) become each event's
 *  annotations, their text unchanged. */
export function workbenchTable(selections, path, format) {
  const [head, ...rows] = selections.replace(/\n$/, "").split("\n").map((line) => line.split("\t"));
  const n = format.sampleLength;
  const whole = duration(n, format.sampleRate);
  const zone = { zoneId: "Z" };
  const signal = {
    padGaps: false, targetRate: 0, fileOrder: "TIMESTAMP", signalFormat: format,
    fileList: [{ filePath: { path }, fileFormat: format, startTime: EPOCH, zoneId: zone, durationRaw: whole,
                 durationExpected: whole, samplesRaw: n }],
    rootPath: { path: path.slice(0, path.lastIndexOf("/")) },
    durationComposite: whole, durationRaw: whole, extentRaw: { start: 0, end: n },
    extentComposite: { start: 0, end: n }, referenceTime: EPOCH, zoneId: zone,
  };
  const notes = head.slice(7);
  const eventList = rows.map((r) => ({
    id: Number(r[0]), channel: Number(r[2]), groupId: 0, minTime: ns(r[3]), maxTime: ns(r[4]),
    minFreq: Number(r[5]), maxFreq: Number(r[6]), reference: EPOCH, fileList: [path],
    annotationMap: Object.fromEntries(notes.map((c, i) => [c, r[7 + i]])),
  }));
  return JSON.stringify({ TABLE_VERSION: "v3", eventList, signal, displayedColumnIds: null,
                          annotationColumnConfigs: [], measurementColumnConfigs: null }, null, 2) + "\n";
}
