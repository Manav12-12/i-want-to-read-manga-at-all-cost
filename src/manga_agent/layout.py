from __future__ import annotations

from manga_agent.models import BoundingBox, LayoutFitResult

CHAR_WIDTH_RATIO = 0.56
LINE_HEIGHT_RATIO = 1.28
WRAP_EFFICIENCY = 0.85


def _split_paragraphs(text: str) -> list[list[str]]:
    paragraphs: list[list[str]] = []
    for raw_line in text.splitlines():
        words = raw_line.split()
        if words:
            paragraphs.append(words)
    return paragraphs


def _wrap_paragraphs(
    paragraphs: list[list[str]],
    chars_per_line: int,
    *,
    allow_word_break: bool,
) -> list[str] | None:
    if chars_per_line <= 0:
        return None

    lines: list[str] = []
    for words in paragraphs:
        current = ""
        for word in words:
            if len(word) > chars_per_line:
                if not allow_word_break:
                    return None
                if current:
                    lines.append(current)
                    current = ""
                chunks = [
                    word[idx : idx + chars_per_line]
                    for idx in range(0, len(word), chars_per_line)
                ]
                lines.extend(chunks[:-1])
                current = chunks[-1]
                continue

            if not current:
                current = word
            elif len(current) + 1 + len(word) <= chars_per_line:
                current = f"{current} {word}"
            else:
                lines.append(current)
                current = word

        if current:
            lines.append(current)

    return lines


def _grid_capacity(usable_w: float, usable_h: float, font_px: int) -> tuple[int, int]:
    char_w = CHAR_WIDTH_RATIO * font_px
    line_h = LINE_HEIGHT_RATIO * font_px
    chars_per_line = int(usable_w // char_w) if usable_w > 0.0 and char_w > 0.0 else 0
    max_lines = int(usable_h // line_h) if usable_h > 0.0 and line_h > 0.0 else 0
    return chars_per_line, max_lines


def _compute_overflow_ratio(
    lines: list[str],
    font_px: int,
    usable_w: float,
    usable_h: float,
    *,
    fits: bool,
) -> float:
    if not lines:
        return 0.0

    char_w = CHAR_WIDTH_RATIO * font_px
    line_h = LINE_HEIGHT_RATIO * font_px
    max_line_chars = max(len(line) for line in lines)
    needed_w = max_line_chars * char_w
    needed_h = len(lines) * line_h

    if usable_w <= 0.0 or usable_h <= 0.0:
        total_chars = sum(len(line) for line in lines)
        return round(max(2.0, float(total_chars)), 4)

    ratio = max(needed_w / usable_w, needed_h / usable_h)
    if fits:
        return round(min(1.0, ratio), 4)
    return round(max(1.01, ratio), 4)


def fit_text_to_bubble(
    bubble_id: str,
    bbox: BoundingBox,
    text: str,
    min_font_px: int = 11,
    max_font_px: int = 22,
    padding_ratio: float = 0.12,
) -> LayoutFitResult:
    """Deterministically fit English text inside a speech-bubble bounding box."""
    min_px = max(1, int(min_font_px))
    max_px = max(min_px, int(max_font_px))
    clamped_padding = min(max(float(padding_ratio), 0.0), 0.45)

    usable_w = max(0.0, float(bbox.width) * (1.0 - 2.0 * clamped_padding))
    usable_h = max(0.0, float(bbox.height) * (1.0 - 2.0 * clamped_padding))

    min_cpl, min_max_lines = _grid_capacity(usable_w, usable_h, min_px)
    raw_grid = min_cpl * min_max_lines
    max_chars_hint = max(1, int(raw_grid * WRAP_EFFICIENCY)) if raw_grid > 0 else 0

    paragraphs = _split_paragraphs(text)
    if not paragraphs:
        return LayoutFitResult(
            bubble_id=bubble_id,
            fits=True,
            font_px=max_px,
            lines=[],
            max_chars_hint=max_chars_hint,
            overflow_ratio=0.0,
        )

    normalized_text = "\n".join(" ".join(words) for words in paragraphs)

    # Binary search for the largest font size that wraps cleanly without breaking words.
    low = min_px
    high = max_px
    best_font: int | None = None
    best_lines: list[str] | None = None

    while low <= high:
        mid = (low + high) // 2
        cpl, max_lines = _grid_capacity(usable_w, usable_h, mid)
        wrapped = (
            _wrap_paragraphs(paragraphs, cpl, allow_word_break=False)
            if cpl > 0 and max_lines > 0
            else None
        )
        if wrapped is not None and len(wrapped) <= max_lines:
            best_font = mid
            best_lines = wrapped
            low = mid + 1
        else:
            high = mid - 1

    if best_font is not None and best_lines is not None:
        return LayoutFitResult(
            bubble_id=bubble_id,
            fits=True,
            font_px=best_font,
            lines=best_lines,
            max_chars_hint=max_chars_hint,
            overflow_ratio=_compute_overflow_ratio(
                best_lines, best_font, usable_w, usable_h, fits=True
            ),
        )

    # Fall back to safe long-token breaking at min_font_px.
    fallback_lines = _wrap_paragraphs(paragraphs, min_cpl, allow_word_break=True)
    if fallback_lines is not None and min_max_lines > 0 and len(fallback_lines) <= min_max_lines:
        return LayoutFitResult(
            bubble_id=bubble_id,
            fits=True,
            font_px=min_px,
            lines=fallback_lines,
            max_chars_hint=max_chars_hint,
            overflow_ratio=_compute_overflow_ratio(
                fallback_lines, min_px, usable_w, usable_h, fits=True
            ),
        )

    overflow_lines = fallback_lines if fallback_lines is not None else [normalized_text]
    if max_chars_hint >= len(normalized_text):
        max_chars_hint = max(0, len(normalized_text) - 1)

    return LayoutFitResult(
        bubble_id=bubble_id,
        fits=False,
        font_px=min_px,
        lines=overflow_lines,
        max_chars_hint=max_chars_hint,
        overflow_ratio=_compute_overflow_ratio(
            overflow_lines, min_px, usable_w, usable_h, fits=False
        ),
    )
