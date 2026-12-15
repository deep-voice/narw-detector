import { describe, expect, it } from "vitest";
import { details, gmailUrl, issueUrl, mailUrl, note, type Info } from "./report";

const info: Info = {
  version: "abc1234", browser: "TestBrowser/1.0", threads: "multi-threaded", model: "ready",
  recordings: "2 (1 scanned, 0 failed; 2 from NOAA's archive)",
  open: "gs://noaa-passive-bioacoustic/nefsc/a.flac (48 kHz, 4:00:01)", threshold: 0.6,
};

describe("report", () => {
  it("lists the app's details and the last messages", () => {
    note("Could not open that recording. another recording was opened");
    const text = details(info);
    expect(text).toContain("- Version: abc1234");
    expect(text).toContain("- Open: gs://noaa-passive-bioacoustic/nefsc/a.flac (48 kHz, 4:00:01)");
    expect(text).toContain("- Threshold: 0.60");
    expect(text).toMatch(/- Recent messages:\n {2}- \d\d:\d\d:\d\d Could not open that recording/);
  });

  it("leaves out the open recording when there is none", () => {
    expect(details({ ...info, open: null })).not.toContain("- Open:");
  });

  it("keeps only the last eight messages", () => {
    for (let i = 0; i < 12; i++) note(`message ${i}`);
    const text = details(info);
    expect(text).not.toContain("message 3");
    expect(text).toContain("message 4");
    expect(text).toContain("message 11");
  });

  it("opens a new issue on the repository with the details as its body", () => {
    const url = new URL(issueUrl(info));
    expect(url.origin + url.pathname).toBe("https://github.com/deep-voice/narw-detector/issues/new");
    expect(url.searchParams.get("body")).toContain("- Version: abc1234");
  });

  it("writes an email to the contact address with the details", () => {
    const url = mailUrl(info);
    expect(url.startsWith("mailto:naama@deepvoicefoundation.com?subject=")).toBe(true);
    expect(decodeURIComponent(url.split("&body=")[1])).toContain("- Browser: TestBrowser/1.0");
  });

  it("writes the same email as a new message in Gmail", () => {
    const url = new URL(gmailUrl(info));
    expect(url.origin + url.pathname).toBe("https://mail.google.com/mail/");
    expect(url.searchParams.get("view")).toBe("cm");
    expect(url.searchParams.get("to")).toBe("naama@deepvoicefoundation.com");
    expect(url.searchParams.get("su")).toBe("Right whale upcall detector: a bug");
    expect(url.searchParams.get("body")).toContain("- Browser: TestBrowser/1.0");
  });
});
