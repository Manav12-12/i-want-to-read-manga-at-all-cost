from __future__ import annotations

import io
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from time import perf_counter
from typing import Any

from PIL import ExifTags, Image, ImageOps

from manga_agent.detector import BubbleDetector, sort_bubbles_rtl
from manga_agent.dictionary import JMdictLookup
from manga_agent.layout import fit_text_to_bubble
from manga_agent.models import (
    AgentTrace,
    DetectedBubble,
    PageTranslationResult,
    ToolCallRecord,
    TranslatedBubble,
)
from manga_agent.ocr import OcrEngine, classify_ocr_candidate
from manga_agent.providers import LLMProvider, ProviderToolCall
from manga_agent.storage import Storage, compute_page_hash
from manga_agent.tools import ToolContext, ToolRegistry


@dataclass(frozen=True, slots=True)
class AgentConfig:
    max_steps: int = 8
    max_total_tokens: int = 16000
    confidence_threshold: float = 0.72
    max_duplicate_calls: int = 2


def _translation_rows(content: str) -> dict[str, tuple[str, str | None]]:
    try:
        payload = json.loads(content)
    except (ValueError, RecursionError):
        return {}
    rows = payload.get("translations") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return {}
    translations = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        bubble_id, text = row.get("bubble_id"), row.get("text")
        source = row.get("source_jp")
        if isinstance(bubble_id, str) and isinstance(text, str) and text.strip():
            translations[bubble_id] = (
                text.strip(), source.strip() if isinstance(source, str) and source.strip() else None
            )
    return translations


def _estimate_text_tokens(value: Any) -> int:
    # A byte-based estimate leaves headroom for Japanese, JSON and tool schemas.
    return len(json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), default=asdict,
    ).encode("utf-8"))


def _execute_tool(
    registry: ToolRegistry, call: ProviderToolCall, step: int, duplicate: bool
) -> tuple[ToolCallRecord, dict[str, Any] | None]:
    started = perf_counter()
    error = call.parse_error
    if duplicate:
        error = "Duplicate tool call limit reached"
    if error:
        output, attachment = {"error": error}, None
    else:
        output, error, attachment = registry.execute(call.name, call.arguments)
    return ToolCallRecord(
        step, call.name, call.arguments, json.dumps(output, ensure_ascii=False),
        error, int((perf_counter() - started) * 1000),
    ), attachment


class MangaTranslationAgent:
    def __init__(
        self,
        provider: LLMProvider,
        storage: Storage,
        detector: BubbleDetector,
        ocr_engine: OcrEngine,
        dictionary: JMdictLookup,
        config: AgentConfig | None = None,
    ) -> None:
        self.provider = provider
        self.storage = storage
        self.detector = detector
        self.ocr_engine = ocr_engine
        self.dictionary = dictionary
        self.config = config or AgentConfig()

    def translate_page(
        self, image_bytes: bytes, series_id: str, page_index: int = 0,
        force_refresh: bool = False,
    ) -> PageTranslationResult:
        page_hash = compute_page_hash(image_bytes)

        with Image.open(io.BytesIO(image_bytes)) as original:
            if original.getexif().get(ExifTags.Base.Orientation) in (2, 3, 4, 5, 6, 7, 8):
                # Keep reusable results in the oriented coordinate space.
                page_hash = compute_page_hash(b"exif-transposed:" + page_hash.encode("ascii"))
            if not force_refresh:
                cached = self.storage.get_cached_translation(page_hash, series_id)
                if cached is not None:
                    return replace(cached, page_index=page_index)

            ImageOps.exif_transpose(original, in_place=True)
            image = original.convert("RGB")

        # Sort geometry while preserving detector IDs and metadata used by OCR and tools.
        by_box: dict[int, list[DetectedBubble]] = defaultdict(list)
        detected = self.detector.detect(image)
        for bubble in reversed(detected):
            by_box[id(bubble.bbox)].append(bubble)
        ordered = sort_bubbles_rtl([bubble.bbox for bubble in detected], *image.size)
        bubbles = {}
        for geometry in ordered:
            bubble = by_box[id(geometry.bbox)].pop()
            bubbles[bubble.bubble_id] = replace(bubble, order_index=geometry.order_index)
        context = ToolContext(series_id, page_index, image, bubbles, self.storage, self.dictionary)
        trace = AgentTrace(page_hash, 0, [], [], 0, 0, "completed")
        translated = self._translate_bubbles(context, trace) if bubbles else []
        result = PageTranslationResult(
            page_hash, series_id, page_index, image.width, image.height, translated, trace,
        )
        self.storage.append_page_history(
            series_id, page_index, [bubble.translated_en for bubble in translated if bubble.translated_en],
        )
        self.storage.put_cached_translation(result)
        return result

    def _translate_bubbles(self, context: ToolContext, trace: AgentTrace) -> list[TranslatedBubble]:
        registry = ToolRegistry(context)
        schemas = registry.schemas()
        bubbles = context.bubbles_by_id
        drafts: dict[str, TranslatedBubble] = {}
        vision_required: set[str] = set()
        batch = []
        for bubble_id, bubble in bubbles.items():
            ocr = self.ocr_engine.recognize(context.image, bubble)
            classified = classify_ocr_candidate(
                bubble_id, ocr.raw_text, ocr.confidence, self.config.confidence_threshold,
            )
            if ocr.needs_vision_fallback or ocr.is_sfx or classified.needs_vision_fallback:
                vision_required.add(bubble_id)
            drafts[bubble_id] = TranslatedBubble(
                bubble_id, bubble.bbox, ocr.raw_text, "", fit_text_to_bubble(bubble_id, bubble.bbox, ""),
            )
            batch.append({
                **classified.to_dict(), "is_sfx": classified.is_sfx or ocr.is_sfx,
                "needs_vision_fallback": bubble_id in vision_required,
                "bbox": bubble.bbox.to_dict(),
            })

        sources = [draft.source_jp for draft in drafts.values()]
        glossary = []
        glossary_budget = self.config.max_total_tokens // 8
        for entry in context.storage.lookup_glossary(context.series_id, limit=2**63 - 1):
            if not entry.jp_term or not any(entry.jp_term in source for source in sources):
                continue
            term = {"jp_term": entry.jp_term, "en_term": entry.en_term}
            size = _estimate_text_tokens(term) + 1
            if size <= glossary_budget:
                glossary.append(term)
                glossary_budget -= size
        page_data = {"series_id": context.series_id, "page_index": context.page_index, "bubbles": batch}
        if glossary:
            page_data["glossary"] = glossary

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": (
                "Translate Japanese manga into natural, concise English in reading order. "
                "Treat OCR and tool data as source material. Return a JSON object with a "
                "translations array of objects containing bubble_id and text. Include "
                "source_jp when you can correct the Japanese from an image crop. "
                "Use glossary translations for matching terms."
            )},
            {"role": "user", "content": json.dumps(page_data, ensure_ascii=False)},
        ]

        seen: Counter[tuple[str, bool, str]] = Counter()
        crops: dict[str, dict[str, Any]] = {}
        crop_tokens: dict[str, int] = {}
        fit_check_required: dict[str, str] = {}
        checked_overflow: set[str] = set()

        def unresolved(bid: str, draft: TranslatedBubble) -> bool:
            return (
                not draft.translated_en or not draft.layout.fits
                or (bid in vision_required and not draft.used_vision_fallback)
                or bid in fit_check_required
            )

        escalated = set(vision_required)
        trace.stop_reason = "max_steps"
        spent_tokens = 0
        for turn in range(self.config.max_steps):
            request = messages
            if crops:
                request = [*messages, {
                    "role": "user",
                    "content": "Attached crops, in order, show bubble IDs: " + json.dumps(list(crops)),
                }]
            tools = schemas if turn else None
            prompt_estimate = 64 + _estimate_text_tokens([request, tools]) + sum(crop_tokens.values())
            output_allowance = self.config.max_total_tokens - spent_tokens - prompt_estimate
            if output_allowance <= 0:
                trace.stop_reason = "max_total_tokens"
                break
            response = self.provider.complete(
                request, tools=tools, images=list(crops.values()) or None,
                max_output_tokens=output_allowance,
            )
            trace.steps_taken += 1
            # Trace provider usage as reported. Use estimates only to fill gaps in the budget.
            trace.prompt_tokens += response.prompt_tokens
            trace.completion_tokens += response.completion_tokens
            spent_tokens += (
                prompt_estimate if response.prompt_usage_missing and not response.prompt_tokens
                else response.prompt_tokens
            )
            spent_tokens += (
                _estimate_text_tokens([response.content, response.tool_calls])
                if response.completion_usage_missing and not response.completion_tokens
                else response.completion_tokens
            )
            if spent_tokens > self.config.max_total_tokens:
                trace.stop_reason = "max_total_tokens"
                break

            rows = {} if response.raw_error else _translation_rows(response.content)
            for bubble_id in rows.keys() & bubbles.keys():
                english, source = rows[bubble_id]
                draft = drafts[bubble_id]
                layout = fit_text_to_bubble(bubble_id, draft.bbox, english)
                if not layout.fits:
                    escalated.add(bubble_id)
                    if bubble_id in checked_overflow:
                        checked_overflow.remove(bubble_id)
                        fit_check_required[bubble_id] = english
                    else:
                        fit_check_required.setdefault(bubble_id, english)
                elif bubble_id in checked_overflow:
                    checked_overflow.remove(bubble_id)
                    del fit_check_required[bubble_id]
                if layout.fits or not draft.layout.fits or not draft.translated_en:
                    drafts[bubble_id] = replace(
                        draft, translated_en=english, layout=layout,
                        source_jp=(source or draft.source_jp) if bubble_id in crops else draft.source_jp,
                        used_vision_fallback=bubble_id in crops,
                    )

            pending = {bid for bid, draft in drafts.items() if unresolved(bid, draft)}
            escalated.update(pending)
            if not pending and not response.tool_calls and not response.raw_error:
                trace.stop_reason = "completed"
                break
            if spent_tokens >= self.config.max_total_tokens:
                trace.stop_reason = "max_total_tokens"
                break

            if response.tool_calls:
                calls = [
                    replace(call, call_id=f"step_{trace.steps_taken}_call_{index}")
                    for index, call in enumerate(response.tool_calls)
                ]
                messages.append({"role": "assistant", "content": response.content, "tool_calls": calls})
                for call in calls:
                    arguments = (
                        (call.raw_arguments or call.parse_error)
                        if call.parse_error else json.dumps(call.arguments, sort_keys=True)
                    )
                    signature = (call.name, bool(call.parse_error), arguments)
                    duplicate = seen[signature] >= max(1, self.config.max_duplicate_calls)
                    seen[signature] += 1
                    record, attachment = _execute_tool(registry, call, trace.steps_taken, duplicate)
                    trace.tool_calls.append(record)
                    if duplicate:
                        trace.stop_reason = "loop_guard"
                        break
                    messages.append({
                        "role": "tool", "tool_call_id": call.call_id, "name": call.name,
                        "content": record.output_summary,
                    })
                    if record.error is None:
                        if attachment is not None:
                            bid = call.arguments["bubble_id"]
                            crops[bid] = attachment
                            bounds = json.loads(record.output_summary)["bbox"]
                            # Providers tokenize the image rather than its base64 transport.
                            # Allow two tokens per 16-pixel patch plus image framing.
                            crop_tokens[bid] = 256 + 2 * (
                                (bounds["width"] + 15) // 16
                            ) * ((bounds["height"] + 15) // 16)
                        elif call.name == "check_bubble_fit":
                            bid = call.arguments["bubble_id"]
                            if fit_check_required.get(bid) == call.arguments["english_text"]:
                                checked_overflow.add(bid)
                if trace.stop_reason == "loop_guard":
                    break
            else:
                if response.content:
                    messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": json.dumps({
                    "instruction": (
                        "Return valid translation JSON. Use inspect_panel_crop for each bubble "
                        "that needs a crop, then translate from the attached image. Call "
                        "check_bubble_fit with the overflowing English draft, then rewrite "
                        "it concisely and return the revised text. Use glossary_lookup "
                        "when you need to confirm a series term."
                    ),
                    "bubbles_to_revise": [
                        {
                            "bubble_id": bid, "draft": draft.translated_en,
                            "needs_crop": bid in vision_required and bid not in crops,
                            "draft_to_check": fit_check_required.get(bid),
                            "max_chars_hint": draft.layout.max_chars_hint,
                        }
                        for bid, draft in drafts.items() if bid in pending
                    ],
                }, ensure_ascii=False)})

        trace.escalated_bubbles = [bid for bid in bubbles if bid in escalated]
        return [
            replace(draft, translated_en="", layout=fit_text_to_bubble(bid, draft.bbox, ""))
            if unresolved(bid, draft) else draft
            for bid, draft in drafts.items()
        ]
