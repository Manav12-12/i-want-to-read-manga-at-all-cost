import hashlib
import io
import json

import pytest
from PIL import Image

from manga_agent.agent import AgentConfig, MangaTranslationAgent
from manga_agent.detector import StaticDetector
from manga_agent.dictionary import JMdictLookup
from manga_agent.models import BoundingBox
from manga_agent.ocr import MockOcrEngine
from manga_agent.providers import LLMResponse, MockLLMProvider, ProviderToolCall
from manga_agent.storage import Storage


def translation(text, **fields):
    return LLMResponse(json.dumps({"translations": [
        {"bubble_id": "b1", "text": text, **fields}
    ]}), prompt_tokens=10, completion_tokens=5)


def tool(name, arguments, **fields):
    return LLMResponse(tool_calls=[ProviderToolCall("call", name, arguments, **fields)])


@pytest.fixture
def page():
    with io.BytesIO() as buffer:
        Image.new("RGB", (400, 600), "white").save(buffer, format="PNG")
        return buffer.getvalue()


@pytest.fixture
def make_agent(tmp_path):
    with Storage(tmp_path / "state.sqlite3") as storage:
        def build(provider, ocr=("早く行こう！", 0.95), config=None):
            return MangaTranslationAgent(
                provider, storage, StaticDetector([BoundingBox(20, 20, 60, 100)]),
                MockOcrEngine({"b1": ocr}), JMdictLookup(), config,
            )
        yield build


def test_agent_fast_path_and_cache_hit(make_agent, page):
    provider = MockLLMProvider([translation("Let's go!"), translation("Hurry!")])
    agent = make_agent(provider)
    first = agent.translate_page(page, "series", 3)
    second = agent.translate_page(page, "series", 3)
    assert first.page_hash == hashlib.sha256(page).hexdigest()
    assert first.bubbles[0].translated_en == "Let's go!"
    assert first.trace.steps_taken == 1
    assert first.trace.stop_reason == "completed"
    assert first.trace.prompt_tokens == 10
    assert first.trace.completion_tokens == 5
    assert not first.cache_hit and second.cache_hit
    assert len(provider.calls) == 1
    assert agent.storage.get_recent_history("series") == [(3, ["Let's go!"])]
    refreshed = agent.translate_page(page, "series", 3, force_refresh=True)
    assert not refreshed.cache_hit and refreshed.bubbles[0].translated_en == "Hurry!"


@pytest.mark.parametrize("ocr", [("何??#", 0.45), ("ゴゴゴゴ", 0.95)])
def test_agent_escalates_ocr_and_repairs_overflow_via_tools(make_agent, page, ocr):
    verbose = "This extraordinarily verbose translation cannot fit inside the narrow bubble."
    provider = MockLLMProvider([
        translation(verbose),
        tool("inspect_panel_crop", {"bubble_id": "b1"}),
        tool("check_bubble_fit", {"bubble_id": "b1", "english_text": verbose}),
        translation("Run!", source_jp="走れ！"),
    ])
    result = make_agent(provider, ocr).translate_page(page, "series")
    assert result.trace.escalated_bubbles == ["b1"]
    assert [call.tool_name for call in result.trace.tool_calls] == [
        "inspect_panel_crop", "check_bubble_fit",
    ]
    assert result.trace.stop_reason == "completed"
    assert provider.calls[2]["images"][0]["mime_type"] == "image/png"
    assert not json.loads(result.trace.tool_calls[1].output_summary)["fits"]
    bubble = result.bubbles[0]
    assert bubble.translated_en == "Run!"
    assert bubble.source_jp == "走れ！"
    assert bubble.layout.fits and bubble.used_vision_fallback


def test_agent_recovers_from_malformed_json(make_agent, page):
    provider = MockLLMProvider([
        LLMResponse("invalid translation JSON"),
        tool("glossary_upsert", {}, raw_arguments="{", parse_error="Invalid JSON"),
        translation("Run!"),
    ])
    result = make_agent(provider).translate_page(page, "series")
    assert result.trace.stop_reason == "completed"
    assert result.trace.tool_calls[0].error == "Invalid JSON"
    assert "Invalid JSON" in provider.calls[2]["messages"][-1]["content"]
    assert result.bubbles[0].translated_en == "Run!"


@pytest.mark.parametrize(("config", "reason", "steps"), [
    (AgentConfig(max_steps=4, max_duplicate_calls=1), "loop_guard", 3),
    (AgentConfig(max_steps=2), "max_steps", 2),
    (AgentConfig(max_total_tokens=15), "max_total_tokens", 0),
])
def test_agent_stops_on_invalid_loop_or_budget(make_agent, page, config, reason, steps):
    provider = MockLLMProvider([
        translation("Run!"),
        tool("unknown_tool", {}),
    ], repeat_last=True)
    result = make_agent(provider, ("何??#", 0.45), config).translate_page(page, "series")
    assert result.trace.stop_reason == reason
    assert result.trace.steps_taken == len(provider.calls) == steps
    assert all(call.error for call in result.trace.tool_calls)
    assert result.bubbles[0].translated_en == ""


def test_agent_allows_corrected_arguments_after_parse_error(make_agent, page):
    provider = MockLLMProvider([
        LLMResponse("invalid translation JSON"),
        tool("get_recent_page_context", {}, raw_arguments="{", parse_error="Invalid JSON"),
        tool("get_recent_page_context", {}),
        translation("Run!"),
    ])
    config = AgentConfig(max_duplicate_calls=1)
    result = make_agent(provider, config=config).translate_page(page, "series")
    assert result.trace.stop_reason == "completed"
    assert [call.error for call in result.trace.tool_calls] == ["Invalid JSON", None]


def test_agent_rejects_tool_side_effect_after_token_overrun(make_agent, page):
    over_budget = tool("glossary_upsert", {"jp_term": "剣", "en_term": "Sword"})
    over_budget.prompt_tokens = 5000
    provider = MockLLMProvider([translation("Run!"), over_budget])
    agent = make_agent(provider, ("何??#", 0.45), AgentConfig(max_total_tokens=5000))
    result = agent.translate_page(page, "series")
    assert result.trace.stop_reason == "max_total_tokens"
    assert result.trace.steps_taken == 2
    assert result.trace.prompt_tokens == 5010
    assert not result.trace.tool_calls
    assert not agent.storage.lookup_glossary("series", "剣")
    assert result.bubbles[0].translated_en == ""


@pytest.mark.parametrize(("ocr", "text"), [
    (("大丈夫ですか？", 0.45), "Are you OK?"),
    (("早く行こう！", 0.95), "A very long translation " * 20),
])
def test_exhausted_repair_leaves_original_visible_and_retries(make_agent, page, ocr, text):
    provider = MockLLMProvider([translation(text)], repeat_last=True)
    agent = make_agent(provider, ocr, AgentConfig(max_steps=1))
    first = agent.translate_page(page, "series")
    second = agent.translate_page(page, "series")
    assert first.bubbles[0].source_jp == ocr[0]
    assert first.bubbles[0].translated_en == ""
    assert first.bubbles[0].layout.lines == []
    assert not second.cache_hit
    assert len(provider.calls) == 2
    assert agent.storage._conn.execute("SELECT count(*) FROM translation_cache").fetchone()[0] == 0


def test_budget_rejects_prompt_before_first_dispatch(make_agent, page):
    provider = MockLLMProvider([translation("Run!")])
    result = make_agent(provider, config=AgentConfig(max_total_tokens=15)).translate_page(page, "s")
    assert result.trace.stop_reason == "max_total_tokens"
    assert result.trace.steps_taken == 0
    assert not provider.calls


def test_agent_ignores_legacy_provisional_cache_row(make_agent, page):
    provider = MockLLMProvider([translation("Draft."), translation("Run!")])
    agent = make_agent(provider)
    legacy = agent.translate_page(page, "series")
    legacy.trace.stop_reason = "max_steps"
    with agent.storage._conn:
        agent.storage._conn.execute(
            "UPDATE translation_cache SET payload_json = ?", (legacy.to_json(),),
        )
    result = agent.translate_page(page, "series")
    assert not result.cache_hit
    assert result.bubbles[0].translated_en == "Run!"


def test_later_prompt_must_fit_after_reported_usage(make_agent, page):
    first = LLMResponse("invalid", prompt_tokens=1400, completion_tokens=100)
    provider = MockLLMProvider([first, translation("Run!")])
    agent = make_agent(provider, config=AgentConfig(max_total_tokens=2000))
    result = agent.translate_page(page, "series")
    assert result.trace.stop_reason == "max_total_tokens"
    assert result.trace.prompt_tokens == 1400
    assert result.trace.completion_tokens == 100
    assert len(provider.calls) == 1
    assert 0 < provider.calls[0]["max_output_tokens"] < 1500


def test_fit_tool_on_final_turn_still_requires_a_rewrite(make_agent, page):
    verbose = "A very long translation " * 20
    fit = tool("check_bubble_fit", {"bubble_id": "b1", "english_text": verbose})
    fit.content = translation("Run!").content
    provider = MockLLMProvider([translation(verbose), fit])
    result = make_agent(provider, config=AgentConfig(max_steps=2)).translate_page(page, "series")
    assert result.trace.stop_reason == "max_steps"
    assert result.trace.tool_calls[0].error is None
    assert result.bubbles[0].translated_en == ""


def test_preserves_resolved_overlay_when_another_bubble_needs_vision(make_agent, page):
    provider = MockLLMProvider([LLMResponse(json.dumps({"translations": [
        {"bubble_id": "b1", "text": "Run!"},
        {"bubble_id": "b2", "text": "Wait!"},
    ]}))])
    agent = make_agent(provider, config=AgentConfig(max_steps=1))
    agent.detector = StaticDetector([
        BoundingBox(100, 20, 60, 100), BoundingBox(20, 20, 60, 100),
    ])
    agent.ocr_engine = MockOcrEngine({"b1": ("走れ！", 0.95), "b2": ("待って！", 0.50)})
    result = agent.translate_page(page, "series")
    assert [bubble.translated_en for bubble in result.bubbles] == ["Run!", ""]
    assert agent.storage.get_cached_translation(result.page_hash, "series") is None
