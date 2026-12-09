import test from "node:test";
import assert from "node:assert/strict";
import { webcrypto } from "node:crypto";
import { readFile } from "node:fs/promises";

// Load the browser ES module without requiring Node's .js module autodetection.
const source = await readFile(new URL("../lib/overlay_math.js", import.meta.url), "utf8");
const {
  intersectClip, resolveObjectPosition, scaleBubbleToDisplay, selectPrefetchTargets, deriveSeriesIdFromUrl, hashImage,
} = await import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);

test("maps natural coordinates to responsive viewport size", () => {
  const bbox = { x: 100, y: 200, width: 200, height: 300 };
  assert.deepEqual(scaleBubbleToDisplay(bbox, 1000, 1500, 500, 750), {
    left: 50, top: 100, width: 100, height: 150, fontScale: 0.5,
  });
  assert.deepEqual(scaleBubbleToDisplay(bbox, 1000, 1500, 500, 375), {
    left: 50, top: 50, width: 100, height: 75, fontScale: 0.25,
  });
});

test("resolves Firefox edge offsets against signed free space", () => {
  const position = "calc(100% - 10px) calc(100% - 20px)";
  assert.deepEqual(resolveObjectPosition(position, 60, 0), { x: 50, y: -20 });
  assert.deepEqual(resolveObjectPosition(position, -60, -40), { x: -70, y: -60 });
});

test("resolves mixed, percentage, and pixel positions", () => {
  assert.deepEqual(resolveObjectPosition("calc(25% + 2.5px) -5px", 30, 40), { x: 10, y: -5 });
  assert.deepEqual(resolveObjectPosition("50% 75%", 30, -40), { x: 15, y: -30 });
});

test("prefetches upcoming untranslated manga pages and skips icons", () => {
  const imgs = [
    { id: "p1", width: 800, height: 1200, translated: true },
    { id: "icon", width: 48, height: 48 },
    { id: "p2", width: 800, height: 1200, translated: false },
    { id: "p3", width: 800, height: 1200, translated: false },
    { id: "p4", width: 800, height: 1200, translated: false },
  ];
  assert.deepEqual(selectPrefetchTargets(imgs, 0).map(({ id }) => id), ["p2", "p3"]);
  assert.deepEqual(selectPrefetchTargets(imgs, 0, 0), []);
});

test("derives a stable series slug across chapter URLs", () => {
  assert.equal(deriveSeriesIdFromUrl("https://example.com/manga/chainsaw-man/ch-12?page=3"), "chainsaw-man");
  assert.equal(deriveSeriesIdFromUrl("https://example.com/manga/chainsaw-man/ch-13"), "chainsaw-man");
});

test("hashes the image bytes using SHA-256", async () => {
  assert.equal(await hashImage(new TextEncoder().encode("abc"), webcrypto.subtle),
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
});

test("unavailable pages leave both lookahead slots for upcoming untranslated pages", () => {
  const manga = { width: 800, height: 1200 };
  const imgs = [
    { ...manga, id: "visible" },
    { ...manga, id: "complete", result: { status: "complete" } },
    { ...manga, id: "pending", pending: true },
    { ...manga, id: "incomplete", result: { status: "incomplete" } },
    { ...manga, id: "error", error: "Translation unavailable" },
    { ...manga, id: "next" },
    { ...manga, id: "later" },
    { ...manga, id: "outside-window" },
  ];
  assert.deepEqual(selectPrefetchTargets(imgs, 0).map(({ id }) => id), ["next", "later"]);
});

test("intersects viewport and nested overflow clips independently by axis", () => {
  const image = { left: -40, top: 20, right: 440, bottom: 700 };
  const viewport = { left: 0, top: 0, right: 500, bottom: 600 };
  const pane = { left: 30, top: 80, right: 400, bottom: 310 };
  const inner = { left: 50, top: 120, right: 320, bottom: 280 };
  const visible = intersectClip(intersectClip(intersectClip(image, viewport), pane, false, true),
    inner, true, false);
  assert.deepEqual(visible, { left: 50, top: 80, right: 320, bottom: 310 });
  assert.equal(intersectClip(visible, { ...pane, top: 310, bottom: 500 }), null);
  assert.equal(intersectClip(null, pane), null);
});
