(async () => {
  const { defaultSettings, deriveSeriesIdFromUrl, isMangaImage, isTranslationAvailable,
    resolveObjectPosition, scaleBubbleToDisplay, selectPrefetchTargets } =
    await import(browser.runtime.getURL("lib/overlay_math.js"));

  const root = document.createElement("div");
  root.id = "mta-overlays";
  const badge = document.createElement("div");
  badge.className = "mta-error";
  badge.setAttribute("role", "status");
  badge.hidden = true;
  root.append(badge);
  document.documentElement.append(root);

  let settings = await browser.storage.local.get(defaultSettings);
  let enabled = true;
  let frame = 0;
  let context;
  let active = 0;
  let prefetchAnchor;
  let prefetchRemaining = 0;
  const pages = new Map();
  const resizeObserver = new ResizeObserver(schedule);
  resizeObserver.observe(document.documentElement);

  function schedule() {
    if (!frame) frame = requestAnimationFrame(() => scan());
  }

  async function request(message) {
    const response = await browser.runtime.sendMessage(message);
    if (response.error) throw new Error(response.error);
    return response.result;
  }

  async function capture(image, src) {
    try {
      const canvas = document.createElement("canvas");
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      canvas.getContext("2d").drawImage(image, 0, 0);
      const encoded = canvas.toDataURL("image/png").split(",")[1];
      if (encoded && encoded.length < 11_900_000) return encoded;
    } catch {
      // A cross-origin image can be displayed but taints the canvas.
    }

    const url = new URL(src);
    if (["http:", "https:"].includes(url.protocol) && url.origin !== location.origin) {
      return request({ type: "mta:capture", src });
    }

    try {
      const response = await fetch(src, { signal: AbortSignal.timeout(15000) });
      if (!response.ok) throw new Error("Image fetch failed.");
      const blob = await response.blob();
      return await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.split(",")[1]);
        reader.onerror = () => reject(reader.error);
        reader.readAsDataURL(blob);
      });
    } catch {
      return request({ type: "mta:capture", src });
    }
  }

  function visible(rect) {
    return rect.width > 0 && rect.height > 0 && rect.bottom > 0 && rect.right > 0 &&
      rect.top < innerHeight && rect.left < innerWidth;
  }

  function pixelStyles(element, values) {
    for (const [key, value] of Object.entries(values)) element.style[key] = `${value}px`;
  }

  function imageContentRect(image, rect, style) {
    const inset = (edge) => parseFloat(style[`border${edge}Width`]) + parseFloat(style[`padding${edge}`]);
    const xScale = rect.width / image.offsetWidth;
    const yScale = rect.height / image.offsetHeight;
    const width = rect.width - (inset("Left") + inset("Right")) * xScale;
    const height = rect.height - (inset("Top") + inset("Bottom")) * yScale;
    return { left: rect.left + inset("Left") * xScale,
      top: rect.top + inset("Top") * yScale, width, height };
  }

  function positionArtwork(image, box, style) {
    const ratioX = box.width / image.naturalWidth;
    const ratioY = box.height / image.naturalHeight;
    const scales = {
      contain: Math.min(ratioX, ratioY),
      cover: Math.max(ratioX, ratioY),
      none: 1,
      "scale-down": Math.min(1, ratioX, ratioY),
    };
    const scale = scales[style.objectFit];
    const width = scale === undefined ? box.width : image.naturalWidth * scale;
    const height = scale === undefined ? box.height : image.naturalHeight * scale;
    const { x, y } = resolveObjectPosition(style.objectPosition, box.width - width, box.height - height);
    return { left: box.left + x, top: box.top + y, width, height };
  }

  function isVerified(bubble) {
    return Boolean(bubble.translated_en?.trim()) && bubble.layout?.fits !== false;
  }

  function isIncomplete(result) {
    if (!result) return false;
    // Older backends expose the termination reason and fit results without a status.
    return result.status === "incomplete" ||
      (result.trace?.stop_reason && result.trace.stop_reason !== "completed") ||
      result.bubbles.some((bubble) => !isVerified(bubble));
  }

  function verifiedOverlays(page, result) {
    const previous = isIncomplete(result) && page.result && page.result.page_hash === result.page_hash
      ? page.bubbles : [];
    const bubbles = new Map(previous.map((bubble) => [bubble.bubble_id, bubble]));
    for (const bubble of result.bubbles) {
      if (isVerified(bubble)) bubbles.set(bubble.bubble_id, bubble);
    }
    return [...bubbles.values()];
  }

  function render(page, rect, style) {
    if (!page.layer) {
      page.layer = document.createElement("div");
      page.layer.className = "mta-page";
      for (const bubble of page.bubbles) {
        const overlay = document.createElement("div");
        overlay.className = "mta-bubble-overlay";
        overlay.textContent = bubble.layout?.lines?.join("\n") || bubble.translated_en;
        page.layer.append(overlay);
      }
      root.append(page.layer);
    }
    page.layer.hidden = false;
    const box = imageContentRect(page.image, rect, style);
    pixelStyles(page.layer, box);
    const artwork = positionArtwork(page.image, box, style);
    const { image_width, image_height } = page.result;
    page.bubbles.forEach((bubble, index) => {
      const scaled = scaleBubbleToDisplay(bubble.bbox, image_width, image_height, artwork.width, artwork.height);
      pixelStyles(page.layer.children[index], {
        left: scaled.left + artwork.left - box.left,
        top: scaled.top + artwork.top - box.top,
        width: scaled.width,
        height: scaled.height,
        fontSize: (bubble.layout?.font_px || 16) * scaled.fontScale,
      });
    });
  }

  function forget(page) {
    resizeObserver.unobserve(page.image);
    page.layer?.remove();
    pages.delete(page.image);
  }

  async function translate(page, config) {
    page.retryRequested = false;
    page.pending = true;
    delete page.error;
    active += 1;
    try {
      const image_base64 = await capture(page.image, page.src);
      if (pages.get(page.image) !== page || page.src !== page.image.currentSrc) return;
      const result = await request({
        type: "mta:translate",
        backendUrl: config.backendUrl,
        payload: { image_base64, series_id: config.seriesId, page_index: page.index },
      });
      page.bubbles = verifiedOverlays(page, result);
      page.result = result;
      page.layer?.remove();
      page.layer = undefined;
    } catch (error) {
      page.error = error.message;
    } finally {
      active -= 1;
      page.pending = false;
      schedule();
    }
  }

  function scan(retryIncomplete = false) {
    if (frame) cancelAnimationFrame(frame);
    frame = 0;
    const config = {
      backendUrl: document.documentElement.dataset.mtaBackend || settings.backendUrl,
      seriesId: settings.seriesId.trim() || deriveSeriesIdFromUrl(location.href),
    };
    const key = JSON.stringify(config);
    if (key !== context) {
      for (const page of pages.values()) forget(page);
      context = key;
    }
    if (!enabled) return;

    const candidates = [];
    const onScreen = [];
    for (const image of document.images) {
      const src = image.currentSrc;
      const width = image.naturalWidth;
      const height = image.naturalHeight;
      let page = pages.get(image);
      if (page && page.src !== src) {
        forget(page);
        page = undefined;
      }
      if (!src || !image.complete || !isMangaImage({ width, height })) continue;
      if (!page) {
        page = { image, src, width, height };
        pages.set(image, page);
        resizeObserver.observe(image);
      }
      page.index = candidates.length;
      candidates.push(page);

      const rect = image.getBoundingClientRect();
      const style = getComputedStyle(image);
      if (visible(rect) && style.visibility === "visible") {
        onScreen.push(page);
        if (page.result) render(page, rect, style);
      } else if (page.layer) {
        page.layer.hidden = true;
      }
    }
    for (const page of pages.values()) {
      if (!page.image.isConnected) forget(page);
    }

    const error = onScreen.find((page) => page.error)?.error;
    const incomplete = onScreen.filter((page) => isIncomplete(page.result));
    if (retryIncomplete) {
      for (const page of incomplete) {
        if (!page.pending) page.retryRequested = true;
      }
    }

    const ready = onScreen.filter((page) => page.retryRequested || isTranslationAvailable(page));
    for (const page of ready.slice(0, Math.max(0, 2 - active))) {
      void translate(page, config);
    }
    const retrying = incomplete.some((page) => page.pending || page.retryRequested);
    badge.hidden = !error && !incomplete.length;
    if (retrying) badge.textContent = "Retrying manga translation…";
    else if (incomplete.length) {
      badge.textContent = error
        ? `Translation incomplete. Retry failed: ${error}. Toggle Alt+T off and on to retry.`
        : "Translation incomplete. Toggle Alt+T off and on to retry.";
    } else if (error) badge.textContent = `Manga translation unavailable: ${error}`;
    const anchor = onScreen.at(-1);
    if (anchor !== prefetchAnchor) {
      prefetchAnchor = anchor;
      prefetchRemaining = 2;
    }
    if (settings.autoPrefetch && active === 0 && anchor && !error && prefetchRemaining > 0) {
      // A completed request must not advance the window while the reader stays put.
      const [next] = selectPrefetchTargets(candidates, anchor.index, prefetchRemaining);
      if (next) {
        prefetchRemaining -= 1;
        void translate(next, config);
      }
    }
  }

  new MutationObserver((changes) => {
    if (changes.some(({ target }) => !root.contains(target))) schedule();
  }).observe(document.documentElement, {
    subtree: true, childList: true, attributes: true,
    attributeFilter: ["src", "srcset", "sizes", "style", "class", "hidden", "data-mta-backend"],
  });

  window.addEventListener("load", schedule, true);
  window.addEventListener("scroll", schedule, { capture: true, passive: true });
  window.addEventListener("resize", schedule);
  document.addEventListener("keydown", (event) => {
    if (!event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
        event.repeat || event.key.toLowerCase() !== "t") return;
    event.preventDefault();
    enabled = !enabled;
    if (enabled) {
      for (const page of pages.values()) delete page.error;
      scan(true);
    }
    root.hidden = !enabled;
  }, true);

  browser.storage.onChanged.addListener(async (_changes, area) => {
    if (area !== "local") return;
    settings = await browser.storage.local.get(defaultSettings);
    for (const page of pages.values()) delete page.error;
    schedule();
  });
  schedule();
})().catch((error) => console.error("Manga Translator Agent failed to initialize", error));
