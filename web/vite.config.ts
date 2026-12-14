import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The two headers that make the page cross-origin isolated, so ONNX Runtime can use threads.
// The dev server sends them itself; on GitHub Pages public/sw.js adds them.
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  base: "./", // GitHub Pages serves the site under /narw-detector/
  plugins: [react()],
  // The detector's worker imports ONNX Runtime from a CDN, which only an ES-module worker can.
  worker: { format: "es" },
  server: { headers: isolation },
  preview: { headers: isolation },
});
