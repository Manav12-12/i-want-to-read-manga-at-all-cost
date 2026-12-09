import { backendOrigin, defaultSettings } from "./lib/overlay_math.js";

const form = document.querySelector("form");
const status = document.querySelector("#status");
const button = form.querySelector("button");
const { backendUrl, seriesId, autoPrefetch } = form.elements;

async function checkBackend(url, prefix = "") {
  status.textContent = prefix + "Checking backend…";
  try {
    const response = await browser.runtime.sendMessage({ type: "mta:health", backendUrl: url });
    if (response.error || response.result?.status !== "ok") throw new Error();
    status.textContent = prefix + "Backend connected.";
  } catch {
    status.textContent = prefix + "Backend unavailable.";
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  button.disabled = true;
  try {
    const url = backendOrigin(backendUrl.value.trim());
    await browser.storage.local.set({
      backendUrl: url,
      seriesId: seriesId.value.trim(),
      autoPrefetch: autoPrefetch.checked,
    });
    backendUrl.value = url;
    await checkBackend(url, "Settings saved. ");
  } catch (error) {
    status.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

try {
  const settings = await browser.storage.local.get(defaultSettings);
  backendUrl.value = settings.backendUrl;
  seriesId.value = settings.seriesId;
  autoPrefetch.checked = settings.autoPrefetch;
  await checkBackend(settings.backendUrl);
  button.disabled = false;
} catch (error) {
  status.textContent = error.message;
}
