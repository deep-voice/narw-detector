// FLAC decoding for the web app, following the format's specification (RFC 9639). A browser's
// own decoder (decodeAudioData) reads a whole file into memory at once, and Chromium's refuses
// sample rates below 3 kHz, so the app decodes FLAC itself, frame by frame, as it scans.
//
// openFlac(blob) gives the reader pipeline.js gives for WAV: {sampleRate, frames, read(lo, hi)},
// the first channel scaled as soundfile reads it as float32 (sample / 2^(bits - 1)). Reads go
// forwards: each read starts at or after the previous one's start, and not past its end.

const CHUNK_BYTES = 1 << 22;          // read from the file 4 MB at a time
const FRAME_BOUND = 1 << 21;          // more than any frame of audio up to 24 bits holds
const MAX_BLOCK = 65536;
const SAMPLE_BITS = [0, 8, 12, -1, 16, 20, 24, 32];   // header code -> bits (0: STREAMINFO's)
const END = new Error("end of data");

/** Bits from a byte array, most significant first. Bits past the end read as zeros. */
class Bits {
  reset(bytes, at) {
    this.b = bytes;
    this.pos = at;          // the next byte to load into the cache
    this.cache = 0;         // `count` unread bits, left-aligned in 32; the rest are zero
    this.count = 0;
  }

  /** An unsigned n-bit value, n <= 32. */
  read(n) {
    if (n > 24) return this.read(n - 16) * 65536 + this.read(16);
    if (n === 0) return 0;
    while (this.count < n) {
      this.cache = (this.cache | (this.b[this.pos++] << (24 - this.count))) >>> 0;
      this.count += 8;
    }
    const v = this.cache >>> (32 - n);
    this.cache = (this.cache << n) >>> 0;
    this.count -= n;
    return v;
  }

  /** A two's-complement n-bit value. */
  signed(n) {
    const v = this.read(n);
    return n > 0 && v >= 2 ** (n - 1) ? v - 2 ** n : v;
  }

  /** The number of 0 bits before the next 1 bit, which is read too. */
  unary() {
    let q = 0;
    while (this.cache === 0) {
      q += this.count;
      if (this.pos >= this.b.length) throw END;
      this.cache = (this.b[this.pos++] << 24) >>> 0;
      this.count = 8;
    }
    const z = Math.clz32(this.cache);
    this.cache = z === 31 ? 0 : (this.cache << (z + 1)) >>> 0;
    this.count -= z + 1;
    return q + z;
  }

  /** Skips to the next whole byte; returns its index. */
  align() {
    this.read(this.count & 7);
    return this.pos - this.count / 8;
  }
}

function badFrame() {
  return new Error("the FLAC file is damaged (a frame cannot be decoded)");
}

function blockSize(code, bits) {
  if (code === 0) throw badFrame();
  if (code === 1) return 192;
  if (code <= 5) return 576 << (code - 2);
  if (code === 6) return bits.read(8) + 1;
  if (code === 7) return bits.read(16) + 1;
  return 256 << (code - 8);
}

/** Rice-coded residuals into out[order, n). */
function residual(bits, out, n, order) {
  const method = bits.read(2);
  if (method > 1) throw badFrame();
  const paramBits = method ? 5 : 4;
  const escape = method ? 31 : 15;
  const partitions = bits.read(4);
  const size = n >> partitions;
  let i = order;
  for (let p = 0; p < 1 << partitions; p++) {
    const end = (p + 1) * size;
    const k = bits.read(paramBits);
    if (k === escape) {
      const width = bits.read(5);
      for (; i < end; i++) out[i] = bits.signed(width);
    } else {
      for (; i < end; i++) {
        const v = bits.unary() * 2 ** k + bits.read(k);
        out[i] = (v >>> 1) ^ -(v & 1);
      }
    }
  }
}

function fixed(bits, out, n, sampleBits, order) {
  for (let i = 0; i < order; i++) out[i] = bits.signed(sampleBits);
  residual(bits, out, n, order);
  if (order === 1) for (let i = 1; i < n; i++) out[i] += out[i - 1];
  if (order === 2) for (let i = 2; i < n; i++) out[i] += 2 * out[i - 1] - out[i - 2];
  if (order === 3) {
    for (let i = 3; i < n; i++) out[i] += 3 * out[i - 1] - 3 * out[i - 2] + out[i - 3];
  }
  if (order === 4) {
    for (let i = 4; i < n; i++) {
      out[i] += 4 * out[i - 1] - 6 * out[i - 2] + 4 * out[i - 3] - out[i - 4];
    }
  }
}

function lpc(bits, out, n, sampleBits, order) {
  for (let i = 0; i < order; i++) out[i] = bits.signed(sampleBits);
  const precision = bits.read(4) + 1;
  const shift = bits.signed(5);
  if (precision === 16 || shift < 0) throw badFrame();
  const coefs = new Float64Array(order);
  for (let j = 0; j < order; j++) coefs[j] = bits.signed(precision);
  residual(bits, out, n, order);
  // Exact in float64: |sum| < 32 coefficients * 2^15 * 2^25 for audio up to 24 bits.
  const scale = 2 ** shift;
  for (let i = order; i < n; i++) {
    let sum = 0;
    for (let j = 0; j < order; j++) sum += coefs[j] * out[i - 1 - j];
    out[i] += Math.floor(sum / scale);
  }
}

/** One channel's subframe: n samples into out. */
function subframe(bits, out, n, sampleBits) {
  if (bits.read(1)) throw badFrame();
  const type = bits.read(6);
  const wasted = bits.read(1) ? bits.unary() + 1 : 0;
  const b = sampleBits - wasted;
  if (type === 0) out.fill(bits.signed(b), 0, n);
  else if (type === 1) for (let i = 0; i < n; i++) out[i] = bits.signed(b);
  else if (type >= 8 && type <= 12) fixed(bits, out, n, b, type - 8);
  else if (type >= 32) lpc(bits, out, n, b, type - 31);
  else throw badFrame();
  if (wasted) for (let i = 0; i < n; i++) out[i] <<= wasted;
}

function streamInfo(b) {
  return {
    sampleRate: (b[10] << 12) | (b[11] << 4) | (b[12] >> 4),
    channels: ((b[12] >> 1) & 7) + 1,
    depth: (((b[12] & 1) << 4) | (b[13] >> 4)) + 1,
    frames: (b[13] & 0x0f) * 2 ** 32 + (((b[14] << 24) | (b[15] << 16) | (b[16] << 8) | b[17]) >>> 0),
  };
}

class FlacReader {
  constructor(blob, info, firstFrame) {
    Object.assign(this, info);
    this.blob = blob;
    this.fileAt = firstFrame;       // the next file byte to fetch
    this.bits = new Bits();
    this.bits.reset(new Uint8Array(0), 0);
    this.chan = Array.from({ length: info.channels }, () => new Int32Array(MAX_BLOCK));
    this.scale = 2 ** (1 - info.depth);
    this.decoded = 0;
    this.mixed = new Int32Array(MAX_BLOCK); // a stereo channel, decorrelation undone
    /** The channel read, from 0 (pipeline.js openAudio sets it). */
    this.channel = 0;
    this.pcm = new Float64Array(0); // the channel's samples [pcmStart, pcmStart + pcmLen)
    this.pcmStart = 0;
    this.pcmLen = 0;
  }

  /** The channel's samples [lo, hi), as float32 values in a Float64Array. */
  async read(lo, hi) {
    if (lo < this.pcmStart || lo > this.pcmStart + this.pcmLen) {
      throw new Error("a FLAC file is read forwards only");
    }
    const drop = lo - this.pcmStart;
    this.pcm.copyWithin(0, drop, this.pcmLen);
    this.pcmStart = lo;
    this.pcmLen -= drop;
    while (this.pcmStart + this.pcmLen < hi) await this.decodeNext();
    return this.pcm.slice(0, hi - lo);
  }

  async decodeNext() {
    const [n, mode] = await this.nextFrame();
    this.append(this.samplesOf(this.channel, n, mode), Math.min(n, this.frames - this.decoded));
  }

  /** Decodes every frame to the end of the file, or until done() is true, giving each channel's
   *  samples to see(channel, samples, n). */
  async eachFrame(see, done) {
    while (this.decoded < this.frames && !done()) {
      const [n, mode] = await this.nextFrame();
      const m = Math.min(n, this.frames - this.decoded);
      for (let c = 0; c < this.channels; c++) see(c, this.samplesOf(c, n, mode), m);
      this.decoded += m;
    }
  }

  /** Reads the next frame into this.chan; returns [samples per channel, channel assignment]. */
  async nextFrame() {
    let at = this.bits.align();
    if (this.bits.b.length - at < FRAME_BOUND && this.fileAt < this.blob.size) {
      const more = new Uint8Array(
        await this.blob.slice(this.fileAt, this.fileAt + CHUNK_BYTES).arrayBuffer());
      this.fileAt += more.length;
      const bytes = new Uint8Array(this.bits.b.length - at + more.length);
      bytes.set(this.bits.b.subarray(at));
      bytes.set(more, bytes.length - more.length);
      this.bits.reset(bytes, 0);
      at = 0;
    }
    if (at >= this.bits.b.length) throw this.cutOff();
    let n;
    let mode;
    try {
      [n, mode] = this.decodeFrame();
    } catch (e) {
      throw e === END ? this.cutOff() : e;
    }
    if (this.bits.align() > this.bits.b.length) throw this.cutOff();
    return [n, mode];
  }

  /** Decodes one frame into this.chan; returns [samples per channel, channel assignment]. */
  decodeFrame() {
    const bits = this.bits;
    if (bits.read(15) !== 0x7ffc) throw badFrame();     // the sync code
    bits.read(1);
    const sizeCode = bits.read(4);
    const rateCode = bits.read(4);
    const mode = bits.read(4);
    const depthCode = bits.read(3);
    bits.read(1);
    const lead = bits.read(8);                              // frame number, coded like UTF-8
    for (let k = Math.clz32(~(lead << 24)) - 1; k > 0; k--) bits.read(8);
    const n = blockSize(sizeCode, bits);
    if (rateCode === 12) bits.read(8);
    else if (rateCode === 13 || rateCode === 14) bits.read(16);
    bits.read(8);                                           // header CRC-8
    const depth = depthCode === 0 ? this.depth : SAMPLE_BITS[depthCode];
    if (depth !== this.depth || mode > 10) throw badFrame();
    const channels = mode < 8 ? mode + 1 : 2;
    for (let c = 0; c < channels; c++) {
      const side = (mode === 8 && c === 1) || (mode === 9 && c === 0) || (mode === 10 && c === 1);
      subframe(bits, this.chan[c], n, depth + (side ? 1 : 0));
    }
    bits.align();
    bits.read(16);                                          // frame CRC-16
    return [n, mode];
  }

  /** Channel c's samples in the frame just decoded, undoing stereo decorrelation. */
  samplesOf(c, n, mode) {
    if (mode < 8 || (mode === 8 && c === 0)) return this.chan[c];
    const [a, b] = this.chan;
    const out = this.mixed;
    for (let i = 0; i < n; i++) {
      if (mode === 8) out[i] = a[i] - b[i];                                   // left, side
      else if (mode === 9) out[i] = c === 0 ? a[i] + b[i] : b[i];             // side, right
      else {                                                                  // mid, side
        const mid = a[i] * 2 + (b[i] & 1);
        out[i] = (c === 0 ? mid + b[i] : mid - b[i]) >> 1;
      }
    }
    return out;
  }

  append(samples, n) {
    if (this.pcmLen + n > this.pcm.length) {
      const bigger = new Float64Array(Math.max(2 * this.pcm.length, this.pcmLen + n));
      bigger.set(this.pcm.subarray(0, this.pcmLen));
      this.pcm = bigger;
    }
    for (let i = 0; i < n; i++) this.pcm[this.pcmLen + i] = samples[i] * this.scale;
    this.pcmLen += n;
    this.decoded += n;
  }

  cutOff() {
    const minutes = (samples) => (samples / this.sampleRate / 60).toFixed(1);
    return new Error(`the file is cut off: it ends after ${minutes(this.decoded)} of its ` +
                     `${minutes(this.frames)} minutes`);
  }
}

/** A FLAC file's reader (see the top of this file). */
export async function openFlac(blob) {
  let at = 4;                                               // after "fLaC"
  let info = null;
  for (let last = false; !last;) {
    const head = new Uint8Array(await blob.slice(at, at + 4).arrayBuffer());
    if (head.length < 4) throw new Error("the FLAC file ends inside its header");
    last = (head[0] & 0x80) !== 0;
    const size = (head[1] << 16) | (head[2] << 8) | head[3];
    if ((head[0] & 0x7f) === 0) {
      info = streamInfo(new Uint8Array(await blob.slice(at + 4, at + 4 + 34).arrayBuffer()));
    }
    at += 4 + size;
  }
  if (!info) throw new Error("the FLAC file has no STREAMINFO block");
  if (info.depth > 24) throw new Error(`${info.depth}-bit FLAC is not supported`);
  if (!info.frames) throw new Error("the FLAC file does not give its length");
  return new FlacReader(blob, info, at);
}
