"""OCR adapters and escalation for uncertain text."""

import re
from collections.abc import Callable, Mapping
from typing import Protocol, runtime_checkable
from unicodedata import category

from PIL import Image

from .models import DetectedBubble, OcrCandidate

_JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff々]")
_KATAKANA = re.compile(r"[ァ-ヺー]+")
Model = Callable[[Image.Image], str]


def classify_ocr_candidate(
    bubble_id: str, text: str, confidence: float, confidence_threshold: float = 0.72
) -> OcrCandidate:
    text = text.strip()
    japanese_count = len(_JAPANESE.findall(text))
    symbols = sum(
        ord(char) < 128 and category(char)[0] in "PS" for char in text
    )
    core = text.rstrip("！？!?。…")
    is_sfx = bool(
        _KATAKANA.fullmatch(core)
        and (core.endswith("ッ") or re.fullmatch(r"(.{1,3})\1+", core))
    )
    escalate = (
        confidence < confidence_threshold
        or japanese_count == 0
        or symbols > japanese_count
        or is_sfx
    )
    return OcrCandidate(bubble_id, text, confidence, is_sfx, escalate)


@runtime_checkable
class OcrEngine(Protocol):
    def recognize(self, page: Image.Image, bubble: DetectedBubble) -> OcrCandidate: ...


def _load_model() -> Model:
    from manga_ocr import MangaOcr

    return MangaOcr()


class MangaOcrEngine:
    def __init__(
        self,
        loader: Callable[[], Model] = _load_model,
        padding_px: int = 4,
        fallback_on_missing: bool = True,
    ):
        self.loader = loader
        self.padding_px = padding_px
        self.fallback_on_missing = fallback_on_missing
        self.model: Model | None = None
        self.unavailable = False

    def is_available(self) -> bool:
        if self.model is None and not self.unavailable:
            try:
                self.model = self.loader()
            except ImportError:
                if not self.fallback_on_missing:
                    raise
                self.unavailable = True
        return self.model is not None

    def recognize(self, page: Image.Image, bubble: DetectedBubble) -> OcrCandidate:
        self.is_available()
        if self.model is None:
            return classify_ocr_candidate(bubble.bubble_id, "", 0.0)
        box = bubble.bbox
        pad = self.padding_px
        crop = page.crop((
            max(0, box.x - pad),
            max(0, box.y - pad),
            min(page.width, box.right + pad),
            min(page.height, box.bottom + pad),
        ))
        # The Manga OCR adapter only returns text. Use a nominal confidence.
        return classify_ocr_candidate(bubble.bubble_id, self.model(crop), 0.85)


class MockOcrEngine:
    def __init__(self, results: Mapping[str, tuple[str, float]] | None = None):
        self.results = dict(results or {})
        self.calls: list[str] = []

    def recognize(self, page: Image.Image, bubble: DetectedBubble) -> OcrCandidate:
        self.calls.append(bubble.bubble_id)
        return classify_ocr_candidate(
            bubble.bubble_id, *self.results.get(bubble.bubble_id, ("", 0.0))
        )
