import "@fontsource-variable/bricolage-grotesque";
import "@fontsource-variable/inter";
import "@fontsource/jetbrains-mono/400.css";
import "@fontsource/jetbrains-mono/500.css";
import "@fontsource/jetbrains-mono/600.css";
import { createRoot } from "react-dom/client";
import "./app.css";
import { noteErrors } from "./engine/report";
import { loadPrefs } from "./prefs";

// A bug report lists the page's last errors (engine/report.ts).
noteErrors();

/** ONNX Runtime uses several threads only on a cross-origin isolated page. A static host such as
 *  GitHub Pages cannot send the two headers that make one, so a service worker (public/sw.js) adds
 *  them, and the page loads once more under it. Tried once per tab: without service workers (a
 *  private window, say) the detector runs on one thread. */
async function isolate() {
  if (self.crossOriginIsolated || !("serviceWorker" in navigator) || sessionStorage.getItem("isolation-tried")) return;
  sessionStorage.setItem("isolation-tried", "1");
  try {
    await navigator.serviceWorker.register(`${import.meta.env.BASE_URL}sw.js`);
    await navigator.serviceWorker.ready;
  } catch {
    return;
  }
  location.reload();
  await new Promise(() => {}); // the page is going away
}

// The store reads the preferences as it is created, so they are in before the app is imported.
// The list comes back as it was before a reload (engine/session.ts), and the recording that was open.
void isolate().then(loadPrefs).then(async () => {
  const { App } = await import("./App");
  const { restoreSession } = await import("./engine/session");
  const restored = await restoreSession().catch(() => undefined);
  createRoot(document.getElementById("root")!).render(<App />);
  await restored?.scans;
  if (restored?.open) void (await import("./store")).openRec(restored.open);
});
