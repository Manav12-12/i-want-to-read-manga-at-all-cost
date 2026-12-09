from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(slots=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    def to_dict(self) -> dict[str, int]:
        return {
            "x": int(self.x),
            "y": int(self.y),
            "width": int(self.width),
            "height": int(self.height),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BoundingBox:
        return cls(
            x=int(data["x"]),
            y=int(data["y"]),
            width=int(data["width"]),
            height=int(data["height"]),
        )


@dataclass(slots=True)
class DetectedBubble:
    bubble_id: str
    bbox: BoundingBox
    order_index: int
    is_vertical: bool = True
    bg_hex: str = "#FFFFFF"

    def to_dict(self) -> dict[str, Any]:
        return {
            "bubble_id": self.bubble_id,
            "bbox": self.bbox.to_dict(),
            "order_index": int(self.order_index),
            "is_vertical": bool(self.is_vertical),
            "bg_hex": self.bg_hex,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DetectedBubble:
        return cls(
            bubble_id=str(data["bubble_id"]),
            bbox=BoundingBox.from_dict(data["bbox"]),
            order_index=int(data["order_index"]),
            is_vertical=bool(data.get("is_vertical", True)),
            bg_hex=str(data.get("bg_hex", "#FFFFFF")),
        )


@dataclass(slots=True)
class OcrCandidate:
    bubble_id: str
    raw_text: str
    confidence: float
    is_sfx: bool = False
    needs_vision_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "bubble_id": self.bubble_id,
            "raw_text": self.raw_text,
            "confidence": float(self.confidence),
            "is_sfx": bool(self.is_sfx),
            "needs_vision_fallback": bool(self.needs_vision_fallback),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OcrCandidate:
        return cls(
            bubble_id=str(data["bubble_id"]),
            raw_text=str(data["raw_text"]),
            confidence=float(data["confidence"]),
            is_sfx=bool(data.get("is_sfx", False)),
            needs_vision_fallback=bool(data.get("needs_vision_fallback", False)),
        )


@dataclass(slots=True)
class GlossaryEntry:
    series_id: str
    jp_term: str
    en_term: str
    category: str
    notes: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "series_id": self.series_id,
            "jp_term": self.jp_term,
            "en_term": self.en_term,
            "category": self.category,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GlossaryEntry:
        return cls(
            series_id=str(data["series_id"]),
            jp_term=str(data["jp_term"]),
            en_term=str(data["en_term"]),
            category=str(data["category"]),
            notes=str(data.get("notes", "")),
        )


@dataclass(slots=True)
class LayoutFitResult:
    bubble_id: str
    fits: bool
    font_px: int
    lines: list[str]
    max_chars_hint: int
    overflow_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "bubble_id": self.bubble_id,
            "fits": bool(self.fits),
            "font_px": int(self.font_px),
            "lines": list(self.lines),
            "max_chars_hint": int(self.max_chars_hint),
            "overflow_ratio": float(self.overflow_ratio),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LayoutFitResult:
        return cls(
            bubble_id=str(data["bubble_id"]),
            fits=bool(data["fits"]),
            font_px=int(data["font_px"]),
            lines=[str(line) for line in data["lines"]],
            max_chars_hint=int(data["max_chars_hint"]),
            overflow_ratio=float(data["overflow_ratio"]),
        )


@dataclass(slots=True)
class TranslatedBubble:
    bubble_id: str
    bbox: BoundingBox
    source_jp: str
    translated_en: str
    layout: LayoutFitResult
    used_vision_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "bubble_id": self.bubble_id,
            "bbox": self.bbox.to_dict(),
            "source_jp": self.source_jp,
            "translated_en": self.translated_en,
            "layout": self.layout.to_dict(),
            "used_vision_fallback": bool(self.used_vision_fallback),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TranslatedBubble:
        return cls(
            bubble_id=str(data["bubble_id"]),
            bbox=BoundingBox.from_dict(data["bbox"]),
            source_jp=str(data["source_jp"]),
            translated_en=str(data["translated_en"]),
            layout=LayoutFitResult.from_dict(data["layout"]),
            used_vision_fallback=bool(data.get("used_vision_fallback", False)),
        )


@dataclass(slots=True)
class ToolCallRecord:
    step: int
    tool_name: str
    arguments: dict[str, Any]
    output_summary: str
    error: str | None = None
    duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "tool_name": self.tool_name,
            "arguments": dict(self.arguments),
            "output_summary": self.output_summary,
            "error": self.error,
            "duration_ms": int(self.duration_ms),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolCallRecord:
        raw_error = data.get("error")
        return cls(
            step=int(data["step"]),
            tool_name=str(data["tool_name"]),
            arguments=dict(data.get("arguments", {})),
            output_summary=str(data["output_summary"]),
            error=None if raw_error is None else str(raw_error),
            duration_ms=int(data.get("duration_ms", 0)),
        )


@dataclass(slots=True)
class AgentTrace:
    page_hash: str
    steps_taken: int
    tool_calls: list[ToolCallRecord]
    escalated_bubbles: list[str]
    prompt_tokens: int
    completion_tokens: int
    stop_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_hash": self.page_hash,
            "steps_taken": int(self.steps_taken),
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "escalated_bubbles": list(self.escalated_bubbles),
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
            "stop_reason": self.stop_reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AgentTrace:
        return cls(
            page_hash=str(data["page_hash"]),
            steps_taken=int(data["steps_taken"]),
            tool_calls=[ToolCallRecord.from_dict(tc) for tc in data.get("tool_calls", [])],
            escalated_bubbles=[str(bid) for bid in data.get("escalated_bubbles", [])],
            prompt_tokens=int(data["prompt_tokens"]),
            completion_tokens=int(data["completion_tokens"]),
            stop_reason=str(data["stop_reason"]),
        )


@dataclass(slots=True)
class PageTranslationResult:
    page_hash: str
    series_id: str
    page_index: int
    image_width: int
    image_height: int
    bubbles: list[TranslatedBubble]
    trace: AgentTrace
    cache_hit: bool = False

    def is_reusable(self) -> bool:
        return self.trace.stop_reason == "completed" and all(
            bubble.translated_en.strip() and bubble.layout.fits
            for bubble in self.bubbles
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_hash": self.page_hash,
            "series_id": self.series_id,
            "page_index": int(self.page_index),
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "bubbles": [bubble.to_dict() for bubble in self.bubbles],
            "trace": self.trace.to_dict(),
            "cache_hit": bool(self.cache_hit),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PageTranslationResult:
        return cls(
            page_hash=str(data["page_hash"]),
            series_id=str(data["series_id"]),
            page_index=int(data["page_index"]),
            image_width=int(data["image_width"]),
            image_height=int(data["image_height"]),
            bubbles=[TranslatedBubble.from_dict(b) for b in data.get("bubbles", [])],
            trace=AgentTrace.from_dict(data["trace"]),
            cache_hit=bool(data.get("cache_hit", False)),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> PageTranslationResult:
        return cls.from_dict(json.loads(raw))
