// A service worker that adds the two headers GitHub Pages cannot send. With them the page is
// cross-origin isolated, which lets ONNX Runtime run the model on several threads
// (SharedArrayBuffer). src/main.tsx registers it. Responses pass through otherwise unchanged.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.cache === "only-if-cached" && request.mode !== "same-origin") return;
  event.respondWith(fetch(request).then((response) => {
    if (response.status === 0) return response;          // opaque: no headers to add
    const headers = new Headers(response.headers);
    headers.set("Cross-Origin-Embedder-Policy", "require-corp");
    headers.set("Cross-Origin-Opener-Policy", "same-origin");
    return new Response(response.body, { status: response.status,
                                         statusText: response.statusText, headers });
  }));
});
