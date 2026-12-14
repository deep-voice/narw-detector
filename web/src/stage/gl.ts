// WebGL2 spectrogram renderer. Tiles are textures of real dB (float16); the level window, the
// colormap and the frequency range are uniforms, so every display control is instant and nothing
// is recomputed. Row 0 of a tile is the lowest frequency and v = 0 is the bottom of the screen,
// so an upsweep rises on screen.
import type { Tile } from "./tiles";

const VERT = `#version 300 es
in vec2 a;
uniform vec2 xr;            // clip-space x range of this quad
out vec2 uv;
void main() {
  uv = a;
  gl_Position = vec4(mix(xr.x, xr.y, a.x), a.y * 2.0 - 1.0, 0.0, 1.0);
}`;

const FRAG = `#version 300 es
precision highp float;
in vec2 uv;
out vec4 o;
uniform sampler2D tile, lut, med;
uniform vec2 ur, vr;        // texture u and v ranges covered by the quad
uniform vec2 lv;            // black and white points, dB
uniform vec2 tap;           // half a screen pixel, in texture units
uniform float flat_, base;  // flatten: subtract each row's median, add the global one back
void main() {
  vec2 p = vec2(mix(ur.x, ur.y, uv.x), mix(vr.x, vr.y, uv.y));
  if (p.y < 0.0 || p.y > 1.0) { o = vec4(0.02, 0.031, 0.059, 1.0); return; }
  // Peak-hold across the pixel footprint, so a column never falls between two samples.
  float d = max(max(texture(tile, p + vec2(-tap.x, -tap.y)).r, texture(tile, p + vec2(tap.x, -tap.y)).r),
                max(texture(tile, p + vec2(-tap.x,  tap.y)).r, texture(tile, p + vec2(tap.x,  tap.y)).r));
  if (flat_ > 0.5) d = d - texture(med, vec2(0.5, p.y)).r + base;
  o = texture(lut, vec2(clamp((d - lv.x) / (lv.y - lv.x), 0.0, 1.0), 0.5));
}`;

export interface DrawTile {
  tile: Tile;
  /** Screen x range in pixels and the tile-u range it shows. */
  x0: number;
  x1: number;
  u0: number;
  u1: number;
}

export class Renderer {
  private gl: WebGL2RenderingContext;
  private u: Record<string, WebGLUniformLocation | null> = {};
  private lutTex: WebGLTexture;
  private medTex: WebGLTexture;

  constructor(private canvas: HTMLCanvasElement) {
    const gl = canvas.getContext("webgl2", { antialias: false, alpha: false });
    if (!gl) throw new Error("This computer's graphics driver does not support WebGL 2");
    this.gl = gl;
    const prog = gl.createProgram()!;
    for (const [type, src] of [
      [gl.VERTEX_SHADER, VERT],
      [gl.FRAGMENT_SHADER, FRAG],
    ] as const) {
      const sh = gl.createShader(type)!;
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh) ?? "shader");
      gl.attachShader(prog, sh);
    }
    gl.linkProgram(prog);
    gl.useProgram(prog);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, "a");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    for (const name of ["xr", "ur", "vr", "lv", "tap", "flat_", "base", "tile", "lut", "med"])
      this.u[name] = gl.getUniformLocation(prog, name);
    gl.uniform1i(this.u.tile, 0);
    gl.uniform1i(this.u.lut, 1);
    gl.uniform1i(this.u.med, 2);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this.lutTex = this.texture(1);
    this.medTex = this.texture(2);
    this.setMedian(new Float32Array(2));
  }

  private texture(unit: number) {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  setLut(lut: Uint8Array) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.lutTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, lut);
  }

  /** Per-frequency-row median dB, for the flatten view. */
  setMedian(median: Float32Array) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.medTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, 1, median.length, 0, gl.RED, gl.FLOAT, median);
  }

  private upload(t: Tile) {
    const gl = this.gl;
    t.tex = this.texture(0);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, t.data.length / t.bins, t.bins, 0, gl.RED, gl.HALF_FLOAT, t.data);
  }

  free(t: Tile) {
    if (t.tex) this.gl.deleteTexture(t.tex);
    t.tex = null;
  }

  /**
   * Draw one frame. `v0`/`v1` are the tile-v coordinates of the bottom and top of the screen;
   * `tap` is how far half a pixel reaches in texture units at the level being drawn.
   */
  draw(
    tiles: DrawTile[],
    o: { width: number; height: number; v0: number; v1: number; loDb: number; hiDb: number; flat: boolean; base: number },
  ) {
    const gl = this.gl;
    if (this.canvas.width !== o.width || this.canvas.height !== o.height) {
      this.canvas.width = o.width;
      this.canvas.height = o.height;
    }
    gl.viewport(0, 0, o.width, o.height);
    gl.clearColor(0.02, 0.031, 0.059, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform2f(this.u.vr, o.v0, o.v1);
    gl.uniform2f(this.u.lv, o.loDb, o.hiDb);
    gl.uniform1f(this.u.flat_, o.flat ? 1 : 0);
    gl.uniform1f(this.u.base, o.base);
    for (const d of tiles) {
      if (!d.tile.tex) this.upload(d.tile);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, d.tile.tex);
      gl.uniform2f(this.u.xr, (d.x0 / o.width) * 2 - 1, (d.x1 / o.width) * 2 - 1);
      gl.uniform2f(this.u.ur, d.u0, d.u1);
      const texelsPerPixelX = ((d.u1 - d.u0) * (d.tile.data.length / d.tile.bins)) / Math.max(1, d.x1 - d.x0);
      const texelsPerPixelY = ((o.v1 - o.v0) * d.tile.bins) / o.height;
      // Only spread the taps when minifying; when magnifying, plain bilinear is the honest picture.
      gl.uniform2f(
        this.u.tap,
        texelsPerPixelX > 1 ? (d.u1 - d.u0) / Math.max(1, d.x1 - d.x0) / 2 : 0,
        texelsPerPixelY > 1 ? (o.v1 - o.v0) / o.height / 2 : 0,
      );
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
  }
}
