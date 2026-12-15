// A bug report: what the user writes, and what the page knows about where things went wrong. It
// opens as a GitHub issue (posting one needs a GitHub account, which keeps bots out) or as an
// email. The address is put together only when the email is asked for, so it is never in the
// page for an address-harvesting scraper to find.

const ISSUES = "https://github.com/deep-voice/narw-detector/issues/new";
const MAILBOX = ["naama", "deepvoicefoundation.com"];

/** What the page knows, for the report (Report.tsx gathers it). */
export interface Info {
  version: string;
  browser: string;
  threads: string;
  model: string;
  recordings: string;
  open: string | null;
  threshold: number;
}

/** The last messages the page showed and the errors it hit, newest last. */
const recent: string[] = [];

export function note(msg: string) {
  recent.push(`${new Date().toISOString().slice(11, 19)} ${msg}`);
  if (recent.length > 8) recent.shift();
}

/** Notes the page's uncaught errors too (main.tsx). */
export function noteErrors() {
  addEventListener("error", (e) => note(`Error: ${e.message}`));
  addEventListener("unhandledrejection", (e) => note(`Error: ${e.reason?.message ?? e.reason}`));
}

/** The app's details, as they go into the report. */
export function details(info: Info) {
  return [
    `- Version: ${info.version}`,
    `- Browser: ${info.browser}`,
    `- Threads: ${info.threads}`,
    `- Model: ${info.model}`,
    `- Recordings: ${info.recordings}`,
    ...(info.open ? [`- Open: ${info.open}`] : []),
    `- Threshold: ${info.threshold.toFixed(2)}`,
    ...(recent.length ? ["- Recent messages:", ...recent.map((m) => `  - ${m}`)] : []),
  ].join("\n");
}

/** The report as it is sent, with room for the user's own words at the top. */
export const body = (info: Info) =>
  `What happened?\n(What you did, what you expected, and what went wrong.)\n\n\nDetails from the app\n${details(info)}\n`;

/** Where an email report goes, put together only when it is asked for. */
export const address = () => MAILBOX.join("@");

const SUBJECT = "Right whale upcall detector: a bug";

export const issueUrl = (info: Info) =>
  `${ISSUES}?${new URLSearchParams({ title: "Bug: ", body: body(info), labels: "bug" })}`;

/** The email, in the computer's email app. */
export const mailUrl = (info: Info) =>
  `mailto:${address()}?subject=${encodeURIComponent(SUBJECT)}&body=${encodeURIComponent(body(info))}`;

/** The email, as a new message in Gmail on the web. */
export const gmailUrl = (info: Info) =>
  `https://mail.google.com/mail/?view=cm&fs=1&to=${encodeURIComponent(address())}`
  + `&su=${encodeURIComponent(SUBJECT)}&body=${encodeURIComponent(body(info))}`;
