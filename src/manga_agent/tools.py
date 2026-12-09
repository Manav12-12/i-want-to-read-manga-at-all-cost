"""Local translation tools and their provider-facing argument schemas."""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PIL import Image

from .dictionary import JMdictLookup
from .layout import fit_text_to_bubble
from .models import BoundingBox, DetectedBubble, GlossaryEntry
from .storage import Storage

_Result = dict[str, Any]
_Attachment = dict[str, str]
_MAX_RESULT_CHARS = 4000
_STRING = {"type": "string"}
_LIMIT = {"type": "integer", "minimum": 1, "maximum": 2**63 - 1}
_JSON_TYPES = {"string": str, "integer": int}


@dataclass
class ToolContext:
    series_id: str
    page_index: int
    image: Image.Image
    bubbles_by_id: dict[str, DetectedBubble]
    storage: Storage
    dictionary: JMdictLookup


@dataclass(frozen=True)
class _Tool:
    description: str
    properties: dict[str, dict[str, Any]]
    required: tuple[str, ...]
    handler: Callable[..., tuple[_Result, _Attachment | None]]

    def schema(self, name: str) -> dict[str, Any]:
        return {
            "name": name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {key: spec.copy() for key, spec in self.properties.items()},
                "required": list(self.required),
                "additionalProperties": False,
            },
        }

    def validate(self, arguments: dict[str, Any]) -> None:
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        for key in self.required:
            if key not in arguments:
                raise ValueError(f"Missing required argument: {key}")
        for key, value in arguments.items():
            if key not in self.properties:
                raise ValueError(f"Unexpected argument: {key}")
            spec = self.properties[key]
            expected = spec["type"]
            if type(value) is not _JSON_TYPES[expected]:
                raise ValueError(f"Argument {key} must be a JSON {expected}")
            if expected == "string":
                try:
                    value.encode("utf-8")
                except UnicodeEncodeError:
                    raise ValueError(f"Argument {key} must contain valid Unicode") from None
            if "minimum" in spec and value < spec["minimum"]:
                raise ValueError(f"Argument {key} must be at least {spec['minimum']}")
            if "maximum" in spec and value > spec["maximum"]:
                raise ValueError(f"Argument {key} must be at most {spec['maximum']}")


def _cap_result(result: _Result) -> _Result:
    serialized = json.dumps(result)
    if len(serialized) <= _MAX_RESULT_CHARS:
        return result

    # The preview is itself a JSON string, so count its escaping overhead too.
    truncated = {"truncated": True, "preview": ""}
    low, high = 0, _MAX_RESULT_CHARS
    while low < high:
        mid = (low + high + 1) // 2
        truncated["preview"] = serialized[:mid]
        if len(json.dumps(truncated)) <= _MAX_RESULT_CHARS:
            low = mid
        else:
            high = mid - 1
    truncated["preview"] = serialized[:low]
    return truncated


class ToolRegistry:
    """Expose JSON schemas and execute their tools against one page."""

    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx
        self._tools = {
            "inspect_panel_crop": _Tool(
                "View a PNG crop of a speech bubble and its surrounding art.",
                {"bubble_id": _STRING, "context_margin_px": {"type": "integer", "minimum": 0}},
                ("bubble_id",),
                self._inspect_panel_crop,
            ),
            "glossary_lookup": _Tool(
                "Find matching glossary entries for the current series.",
                {"query": _STRING, "limit": _LIMIT},
                ("query",),
                self._glossary_lookup,
            ),
            "glossary_upsert": _Tool(
                "Save a consistent translation for a term in the current series.",
                {"jp_term": _STRING, "en_term": _STRING, "category": _STRING, "notes": _STRING},
                ("jp_term", "en_term"),
                self._glossary_upsert,
            ),
            "get_recent_page_context": _Tool(
                "Retrieve recent dialogue from the current series in chronological order.",
                {"limit": _LIMIT},
                (),
                self._get_recent_page_context,
            ),
            "jmdict_lookup": _Tool(
                "Look up a Japanese word in the local dictionary.",
                {"word": _STRING, "limit": _LIMIT},
                ("word",),
                self._jmdict_lookup,
            ),
            "check_bubble_fit": _Tool(
                "Check whether a proposed English translation fits a speech bubble.",
                {"bubble_id": _STRING, "english_text": _STRING},
                ("bubble_id", "english_text"),
                self._check_bubble_fit,
            ),
        }

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema(name) for name, tool in self._tools.items()]

    def execute(
        self, name: str, arguments: dict[str, Any]
    ) -> tuple[_Result, str | None, _Attachment | None]:
        try:
            tool = self._tools.get(name) if isinstance(name, str) else None
            if tool is None:
                raise ValueError(f"Unknown tool: {name}")
            tool.validate(arguments)
            result, attachment = tool.handler(**arguments)
        except ValueError as exc:
            error = str(exc)[:300]
            return {"error": error}, error, None
        return _cap_result(result), None, attachment

    def _bubble(self, bubble_id: str) -> DetectedBubble:
        bubble = self.ctx.bubbles_by_id.get(bubble_id)
        if bubble is None:
            raise ValueError(f"Unknown bubble: {bubble_id}")
        return bubble

    def _inspect_panel_crop(
        self, bubble_id: str, context_margin_px: int = 20
    ) -> tuple[_Result, _Attachment]:
        box = self._bubble(bubble_id).bbox
        image = self.ctx.image
        left = max(0, box.x - context_margin_px)
        top = max(0, box.y - context_margin_px)
        right = min(image.width, box.right + context_margin_px)
        bottom = min(image.height, box.bottom + context_margin_px)
        if left >= right or top >= bottom:
            raise ValueError("Requested crop is empty or outside the page image")

        crop = image.crop((left, top, right, bottom))
        if crop.mode not in {"RGB", "RGBA"}:
            crop = crop.convert("RGBA")
        with io.BytesIO() as output:
            crop.save(output, format="PNG")
            encoded = base64.b64encode(output.getvalue()).decode("ascii")
        bounds = BoundingBox(left, top, right - left, bottom - top)
        return (
            {"bubble_id": bubble_id, "bbox": bounds.to_dict()},
            {"mime_type": "image/png", "data_base64": encoded},
        )

    def _glossary_lookup(self, query: str, limit: int = 50) -> tuple[_Result, None]:
        entries = self.ctx.storage.lookup_glossary(self.ctx.series_id, query, limit)
        return {"entries": [entry.to_dict() for entry in entries]}, None

    def _glossary_upsert(
        self, jp_term: str, en_term: str, category: str = "term", notes: str = ""
    ) -> tuple[_Result, None]:
        entry = GlossaryEntry(self.ctx.series_id, jp_term, en_term, category, notes)
        self.ctx.storage.upsert_glossary(entry)
        return {"entry": entry.to_dict()}, None

    def _get_recent_page_context(self, limit: int = 3) -> tuple[_Result, None]:
        history = self.ctx.storage.get_recent_history(self.ctx.series_id, limit)
        return {"pages": [{"page_index": index, "lines": lines} for index, lines in history]}, None

    def _jmdict_lookup(self, word: str, limit: int = 5) -> tuple[_Result, None]:
        return {"entries": self.ctx.dictionary.lookup(word, limit)}, None

    def _check_bubble_fit(self, bubble_id: str, english_text: str) -> tuple[_Result, None]:
        bubble = self._bubble(bubble_id)
        return fit_text_to_bubble(bubble_id, bubble.bbox, english_text).to_dict(), None
