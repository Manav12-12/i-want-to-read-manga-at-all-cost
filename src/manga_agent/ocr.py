"""OCR adapters and escalation for uncertain text."""

import re
from dataclasses import replace
from collections.abc import Callable, Mapping
from typing import Protocol, runtime_checkable
from unicodedata import category, normalize

from PIL import Image

from .models import DetectedBubble, OcrCandidate

_JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff々]")
_KATAKANA = re.compile(r"[ァ-ヺー]+")
_ELONGATED_SFX = re.compile(r"(?:ドカ|ドゴ|ズド|バ|ガ|ゴ)ー+ン")
_DIALOGUE_PUNCTUATION = frozenset("。、「」『』・…ー〜~.,!?()〈〉《》【】“”‘’\"'")
Model = Callable[[Image.Image], str | tuple[str, float]]


def classify_ocr_candidate(
    bubble_id: str, text: str, confidence: float, confidence_threshold: float = 0.72
) -> OcrCandidate:
    text = text.strip()
    japanese_count = len(_JAPANESE.findall(text))
    normalized = normalize("NFKC", text)
    symbols = sum(
        category(char)[0] in "PS" and char not in _DIALOGUE_PUNCTUATION
        for char in normalized
    )
    # Exclamation and question marks are dialogue on their own, but can be
    # part of a garbled symbol sequence such as "何??#".
    if symbols:
        symbols += normalized.count("!") + normalized.count("?")
    core = text.rstrip("！？!?。…")
    is_sfx = bool(
        _KATAKANA.fullmatch(core)
        and (
            core.endswith("ッ")
            or re.fullmatch(r"(.{1,3})\1+", core)
            or _ELONGATED_SFX.fullmatch(core)
        )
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
        loader: Callable[[], Model] | None = None,
        padding_px: int = 4,
        fallback_on_missing: bool = True,
    ):
        self.loader = loader if loader is not None else _load_model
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
        result = self.model(crop)
        if isinstance(result, tuple):
            text, confidence = result
            if 0.0 <= confidence <= 1.0:
                return classify_ocr_candidate(bubble.bubble_id, text, confidence)
        else:
            text = result
        # Text-only Manga OCR exposes no confidence. Require vision confirmation.
        candidate = classify_ocr_candidate(bubble.bubble_id, text, 0.0)
        return replace(candidate, needs_vision_fallback=True)


class MockOcrEngine:
    def __init__(self, results: Mapping[str, tuple[str, float]] | None = None):
        self.results = dict(results or {})
        self.calls: list[str] = []

    def recognize(self, page: Image.Image, bubble: DetectedBubble) -> OcrCandidate:
        self.calls.append(bubble.bubble_id)
        return classify_ocr_candidate(
            bubble.bubble_id, *self.results.get(bubble.bubble_id, ("", 0.0))
        )
