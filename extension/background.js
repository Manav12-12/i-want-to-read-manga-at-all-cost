const helpers = import(browser.runtime.getURL("lib/overlay_math.js"));
const pending = new Map();

async function backendRequest(origin, path, options) {
  const response = await fetch(origin + path, {
    ...options,
    credentials: "omit",
    redirect: "error",
    signal: AbortSignal.timeout(path === "/health" ? 5000 : 120000),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `Backend returned HTTP ${response.status}`);
  return result;
}

async function captureRemoteImage(src) {
  const url = new URL(src);
  if (!["http:", "https:"].includes(url.protocol)) throw new Error("Unsupported image URL.");
  const response = await fetch(url, { credentials: "include", signal: AbortSignal.timeout(15000) });
  if (!response.ok) throw new Error(`Image returned HTTP ${response.status}`);
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(reader.error);
    response.blob().then((blob) => reader.readAsDataURL(blob)).catch(reject);
  });
}

async function handleMessage(message) {
  const { backendOrigin, defaultSettings, hashImage } = await helpers;
  if (message.type === "mta:capture") return captureRemoteImage(message.src);
  const settings = await browser.storage.local.get(defaultSettings);
  const origin = backendOrigin(message.backendUrl || settings.backendUrl);
  if (message.type === "mta:health") return backendRequest(origin, "/health");

  const { payload } = message;
  const hash = await hashImage(Uint8Array.from(atob(payload.image_base64), (char) => char.charCodeAt(0)));
  const key = JSON.stringify([origin, payload.series_id, hash]);
  if (!pending.has(key)) {
    const request = backendRequest(origin, "/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).finally(() => pending.delete(key));
    pending.set(key, request);
  }
  return pending.get(key);
}

browser.runtime.onMessage.addListener((message) => {
  if (!["mta:capture", "mta:translate", "mta:health"].includes(message?.type)) return undefined;
  return handleMessage(message).then(
    (result) => ({ result }),
    (error) => ({ error: error.message }),
  );
});
