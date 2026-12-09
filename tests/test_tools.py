import base64
import io
import json

import pytest
from PIL import Image

from manga_agent.dictionary import JMdictLookup
from manga_agent.models import BoundingBox, DetectedBubble
from manga_agent.storage import Storage
from manga_agent.tools import ToolContext, ToolRegistry


@pytest.fixture
def registry(tmp_path):
    with Storage(tmp_path / "state.sqlite") as storage:
        image = Image.new("RGB", (100, 150), "white")
        image.putpixel((0, 0), (255, 0, 0))
        bubble = DetectedBubble("b1", BoundingBox(10, 10, 80, 130), order_index=0)
        outside = DetectedBubble("b2", BoundingBox(120, 160, 10, 10), order_index=1)
        yield ToolRegistry(
            ToolContext("s1", 2, image, {"b1": bubble, "b2": outside}, storage, JMdictLookup())
        )


def test_crop_clamps_to_page_and_returns_png(registry):
    result, error, attachment = registry.execute(
        "inspect_panel_crop", {"bubble_id": "b1", "context_margin_px": 20}
    )
    assert error is None
    assert result["bbox"] == {"x": 0, "y": 0, "width": 100, "height": 150}
    assert attachment["mime_type"] == "image/png"
    with Image.open(io.BytesIO(base64.b64decode(attachment["data_base64"], validate=True))) as crop:
        assert crop.format == "PNG"
        assert crop.size == (100, 150)
        assert crop.getpixel((0, 0)) == (255, 0, 0)


def test_bubble_fit(registry):
    result, error, attachment = registry.execute(
        "check_bubble_fit", {"bubble_id": "b1", "english_text": "Run!"}
    )
    assert error is None and attachment is None
    assert result["fits"] is True


@pytest.mark.parametrize(
    ("name", "arguments", "message"),
    [
        ("unknown_tool", {}, "unknown tool"),
        ("glossary_upsert", {"jp_term": "剣"}, "en_term"),
        ("inspect_panel_crop", {"bubble_id": 1}, "bubble_id"),
        ("inspect_panel_crop", {"bubble_id": "b1", "context_margin_px": True}, "integer"),
        ("inspect_panel_crop", {"bubble_id": "b1", "context_margin_px": -1}, "context_margin_px"),
        ("inspect_panel_crop", {"bubble_id": "missing"}, "unknown bubble"),
        ("inspect_panel_crop", {"bubble_id": "b2", "context_margin_px": 0}, "outside"),
        ("get_recent_page_context", [], "object"),
        ("get_recent_page_context", {"limit": 1.0}, "integer"),
        ("get_recent_page_context", {"limit": 10**30}, "limit"),
        ("jmdict_lookup", {"word": "先輩", "extra": None}, "extra"),
    ],
)
def test_invalid_calls_return_structured_errors(registry, name, arguments, message):
    result, error, attachment = registry.execute(name, arguments)
    assert message in error.lower()
    assert result == {"error": error}
    assert attachment is None


def test_glossary_dictionary_and_page_history(registry):
    registry.ctx.storage.append_page_history("other", 1, ["Other series"])
    registry.ctx.storage.append_page_history("s1", 1, ["Earlier dialogue"])
    _, error, _ = registry.execute("glossary_upsert", {"jp_term": "剣", "en_term": "Sword"})
    assert error is None
    result, error, _ = registry.execute("glossary_lookup", {"query": "剣"})
    assert error is None and result["entries"][0]["en_term"] == "Sword"
    result, error, _ = registry.execute("jmdict_lookup", {"word": "先輩"})
    assert error is None and result["entries"]
    result, error, _ = registry.execute("get_recent_page_context", {"limit": 1})
    assert error is None
    assert result["pages"] == [{"page_index": 1, "lines": ["Earlier dialogue"]}]


def test_schemas_cover_all_tools_and_reject_extra_properties(registry):
    schemas = {tool["name"]: tool["parameters"] for tool in registry.schemas()}
    assert set(schemas) == {
        "inspect_panel_crop", "glossary_lookup", "glossary_upsert",
        "get_recent_page_context", "jmdict_lookup", "check_bubble_fit",
    }
    assert schemas["glossary_upsert"]["required"] == ["jp_term", "en_term"]
    assert all(schema["additionalProperties"] is False for schema in schemas.values())


def test_long_results_are_capped(registry):
    registry.ctx.storage.append_page_history("s1", 1, ['剣"\\' * 5000])
    result, error, attachment = registry.execute("get_recent_page_context", {})
    assert error is None and attachment is None
    assert result["truncated"] is True
    assert len(json.dumps(result)) <= 4000
