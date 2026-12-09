import test from "node:test";
import assert from "node:assert/strict";
import { webcrypto } from "node:crypto";
import { readFile } from "node:fs/promises";

// Load the browser ES module without requiring Node's .js module autodetection.
const source = await readFile(new URL("../lib/overlay_math.js", import.meta.url), "utf8");
const {
  scaleBubbleToDisplay, selectPrefetchTargets, deriveSeriesIdFromUrl, hashImage,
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
