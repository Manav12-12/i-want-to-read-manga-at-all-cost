export const defaultSettings = {
  backendUrl: "http://127.0.0.1:8787",
  seriesId: "",
  autoPrefetch: true,
};

export function backendOrigin(value) {
  const url = new URL(value);
  if (!["http:", "https:"].includes(url.protocol) ||
      !["127.0.0.1", "localhost"].includes(url.hostname) ||
      url.username || url.password || url.pathname !== "/" || url.search || url.hash) {
    throw new Error("Enter a local backend origin such as http://127.0.0.1:8787.");
  }
  return url.origin;
}

export function scaleBubbleToDisplay(bbox, naturalWidth, naturalHeight, displayWidth, displayHeight) {
  const xScale = displayWidth / naturalWidth;
  const yScale = displayHeight / naturalHeight;
  return {
    left: bbox.x * xScale,
    top: bbox.y * yScale,
    width: bbox.width * xScale,
    height: bbox.height * yScale,
    fontScale: Math.min(xScale, yScale),
  };
}

function positionOffset(value, freeSpace) {
  const resolveTerm = (term) => term.endsWith("%")
    ? freeSpace * parseFloat(term) / 100
    : parseFloat(term);
  const lengthPercentage = /^-?[\d.]+(?:%|px)$/;
  if (lengthPercentage.test(value)) return resolveTerm(value);

  const sum = /^calc\((-?[\d.]+(?:%|px)) ([+-]) ([\d.]+(?:%|px))\)$/.exec(value);
  if (!sum) return freeSpace / 2;
  const [, first, operator, second] = sum;
  return resolveTerm(first) + (operator === "-" ? -1 : 1) * resolveTerm(second);
}

export function resolveObjectPosition(position, freeWidth, freeHeight) {
  // Firefox serializes edge offsets as calc() length-percentages, one per axis.
  const [x, y] = position.match(/calc\([^()]*\)|\S+/g) ?? [];
  return { x: positionOffset(x, freeWidth), y: positionOffset(y, freeHeight) };
}

export function positionArtwork(contentWidth, contentHeight, naturalWidth, naturalHeight, fit, position) {
  const ratioX = contentWidth / naturalWidth;
  const ratioY = contentHeight / naturalHeight;
  const scales = {
    contain: Math.min(ratioX, ratioY),
    cover: Math.max(ratioX, ratioY),
    none: 1,
    "scale-down": Math.min(1, ratioX, ratioY),
  };
  const scale = scales[fit];
  const width = scale === undefined ? contentWidth : naturalWidth * scale;
  const height = scale === undefined ? contentHeight : naturalHeight * scale;
  const { x, y } = resolveObjectPosition(position, contentWidth - width, contentHeight - height);
  return { x, y, width, height };
}

export function isMangaImage({ width, height }) {
  return width >= 240 && height >= 240;
}

export function isTranslationAvailable(page) {
  return !page.translated && !page.result && !page.pending && !page.error;
}

export function selectPrefetchTargets(imageDescriptors, currentIndex, lookahead = 2) {
  return imageDescriptors.slice(currentIndex + 1)
    .filter((image) => isTranslationAvailable(image) && isMangaImage(image))
    .slice(0, Math.max(0, lookahead));
}

export function deriveSeriesIdFromUrl(urlString) {
  const url = new URL(urlString);
  const parts = url.pathname.split("/").filter(Boolean);
  const marker = parts.findIndex((part) => /^(manga|series|title|comic|webtoon)$/i.test(part));
  const slug = parts[marker + 1] || url.hostname;
  return decodeURIComponent(slug).toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-|-$/g, "") || url.hostname;
}

export async function hashImage(bytes, subtle = crypto.subtle) {
  const digest = await subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

export function intersectClip(rect, clip, clipX = true, clipY = true) {
  if (!rect) return null;
  const left = clipX ? Math.max(rect.left, clip.left) : rect.left;
  const right = clipX ? Math.min(rect.right, clip.right) : rect.right;
  const top = clipY ? Math.max(rect.top, clip.top) : rect.top;
  const bottom = clipY ? Math.min(rect.bottom, clip.bottom) : rect.bottom;
  return left < right && top < bottom ? { left, top, right, bottom } : null;
}
