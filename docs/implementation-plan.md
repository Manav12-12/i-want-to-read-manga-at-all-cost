# Manga Translator Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.
> This plan is also mapped 1:1 to a Templars Next `shared_codebase` plan using `agy` for implementation and read-only `codex` for verification review.

**Goal:** Build a live Japanese-to-English manga translation system combining a Firefox WebExtension overlay UI with a local Python tool-calling agent backend.

**Architecture:** A thin Firefox WebExtension captures visible manga page images, prefetches upcoming pages, and renders toggleable speech-bubble overlays via a local HTTP backend.
The Python backend runs a fast deterministic detection/OCR pipeline upfront, then invokes a bounded LLM tool-calling agent loop only where needed for panel-crop vision inspection, series glossary memory, Japanese dictionary lookup, recent-page context, and deterministic bubble-fit rewrites.
All external providers (OpenAI-compatible, Gemini, Ollama) and OCR/detector engines sit behind clean protocols with deterministic offline mocks for CI and Templars verification.

**Tech Stack:** Python 3.12+ (`dataclasses`, `sqlite3` WAL, `http.server`, `Pillow`, `httpx`, `pytest`), Firefox WebExtension (Manifest V3 with `browser_specific_settings.gecko`, vanilla JS/CSS, Node built-in `node --test`).

**Spec:** User requirements established in conversation (Firefox WebExtension + local Python tool-calling agent backend; provider-agnostic LLM/VLM via env vars + Ollama; deterministic offline mocks for tests; Templars Next delivery via `agy` + `codex` review).

## Global Constraints

- Repository path: `/home/sugoi/Projects/manga-translator-agent`.
- Python version floor: `>=3.11` (verified on Python 3.14.10) with `src/manga_agent` package layout and `pytest` unit/integration tests.
- Browser target: Firefox WebExtension (`manifest.json` with `browser_specific_settings.gecko.id`), tested headlessly with `node --test` (Node 20+) AND verified end-to-end in real Mozilla Firefox (`/usr/bin/firefox`) with temporary add-on installation against a representative manga reader fixture.
- All automated tests MUST pass completely offline with zero API keys and zero external network calls.
- Real LLM/VLM providers MUST be configurable via environment variables (`MANGA_AGENT_PROVIDER=openai|gemini|ollama|mock`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `GEMINI_API_KEY`, `OLLAMA_BASE_URL`, `MANGA_AGENT_MODEL`).
- Local backend binds strictly to `127.0.0.1` by default (default port `8787`) and validates payload size and image format.
- Protected Templars files (`WORKFLOW.md`, `acceptance.json`) MUST NOT be modified by worker tasks.

## Review Focus

- Right-to-left multi-column reading order when a wide narration box spans horizontally across columns: sort by RTL band without scrambling inner dialogue bubbles (pinned in Task 3).
- Low-confidence OCR, garbled kana/kanji, or stylized SFX triggering `inspect_panel_crop` vision fallback instead of silently emitting broken English (pinned in Task 6).
- Translated English overflowing a narrow vertical bubble triggering `check_bubble_fit` -> concise rewrite -> verified fit, and terminating cleanly within `max_steps` if tight fit is impossible (pinned in Task 6).
- Unknown tool names, malformed JSON tool arguments, or repeated identical tool calls caught and recovered cleanly without crashing or infinite loops (pinned in Task 5 and Task 6).
- Duplicate/concurrent prefetch requests for the same image hash hitting the SQLite cache cleanly, while invalid base64 or oversized payloads return HTTP `400`/`413` JSON errors without leaking stack traces (pinned in Task 7).
- Real Firefox browser workflow (loading temporary add-on, capturing a manga page from a reader DOM, translating through the live `127.0.0.1` backend, aligning overlays to scaled bubble coordinates, and toggling original Japanese via `Alt+T`) verified end-to-end in `/usr/bin/firefox` (pinned in Task 9).

---

## File Structure

- `pyproject.toml`: Package metadata, dependencies (`Pillow`, `httpx`), optional `[local-ocr]` extras, `pytest` config, CLI entrypoint `manga-agent`.
- `src/manga_agent/__init__.py`: Public package exports.
- `src/manga_agent/models.py`: Typed dataclasses and JSON serialization for bubbles, OCR candidates, glossary entries, layout results, tool calls, and traces.
- `src/manga_agent/storage.py`: SQLite WAL persistence for per-series glossary, rolling page dialogue history, and SHA-256 image-hash translation cache.
- `src/manga_agent/detector.py`: Pluggable bubble detector protocol, deterministic region extractor fallback, and Japanese RTL reading-order sorter.
- `src/manga_agent/ocr.py`: Pluggable OCR protocol, confidence/SFX/garbage classifier, optional `manga-ocr` adapter, and mock OCR engine.
- `src/manga_agent/dictionary.py`: Local Japanese dictionary/idiom/honorifics lookup (`JMdictLookup`) backed by bundled compact JSON lexicon (`data/jmdict_core.json`) plus optional full JMdict import.
- `src/manga_agent/layout.py`: Deterministic speech-bubble typography and word-wrap solver (`fit_text_to_bubble`).
- `src/manga_agent/providers.py`: Provider-agnostic LLM/VLM client (`OpenAICompatibleProvider`, `GeminiProvider`, `OllamaProvider`, `MockLLMProvider`) with structured tool-calling support and image-crop attachments.
- `src/manga_agent/tools.py`: Typed JSON-Schema tool registry and executors for `inspect_panel_crop`, `glossary_lookup`, `glossary_upsert`, `get_recent_page_context`, `jmdict_lookup`, and `check_bubble_fit`.
- `src/manga_agent/agent.py`: Bounded hybrid translation runtime (`MangaTranslationAgent`): fast-path batched pass + agentic escalation loop with `max_steps`, token cap, loop guard, and full `AgentTrace`.
- `src/manga_agent/server.py`: Local `127.0.0.1` HTTP server (`/health`, `/translate`, `/glossary/{series_id}`) with payload guards, CORS for extension origin, and CLI entrypoint (`src/manga_agent/cli.py`).
- `extension/manifest.json`: Firefox WebExtension Manifest V3 configuration with Gecko ID and permissions.
- `extension/lib/overlay_math.js`: Pure JS helpers for image selection, speculative next-page prefetch queue, SHA-256 hashing, and viewport-scaled bubble overlay coordinates.
- `extension/content.js`: Page scanner, prefetch controller, non-destructive bubble overlay renderer, and `Alt+T` original/translated toggle.
- `extension/background.js`: Extension bridge forwarding translation requests to `http://127.0.0.1:8787`.
- `extension/overlay.css`, `extension/popup.html`, `extension/popup.js`: Overlay styling and popup settings (backend URL, series ID, auto-prefetch toggle, status indicator).
- `tests/`: Python `pytest` test suite mirroring each backend module, `tests/e2e/test_firefox_extension.py` + `tests/e2e/fixtures/reader.html` for real Firefox browser verification, plus `extension/tests/overlay_math.test.mjs` run via `node --test`.

---

### Task 1: Core Data Models and SQLite WAL Storage

**Files:**
- Create: `pyproject.toml`
- Create: `src/manga_agent/__init__.py`
- Create: `src/manga_agent/models.py`
- Create: `src/manga_agent/storage.py`
- Test: `tests/test_storage.py`

**Interfaces:**
- Consumes: Python stdlib (`dataclasses`, `sqlite3`, `json`, `hashlib`, `pathlib`).
- Produces:
  - `BoundingBox(x: int, y: int, width: int, height: int)` with `.area()`, `.center()`, `.to_dict()`, `.from_dict()`
  - `DetectedBubble(bubble_id: str, bbox: BoundingBox, order_index: int, is_vertical: bool = True, bg_hex: str = "#FFFFFF")`
  - `OcrCandidate(bubble_id: str, raw_text: str, confidence: float, is_sfx: bool = False, needs_vision_fallback: bool = False)`
  - `GlossaryEntry(series_id: str, jp_term: str, en_term: str, category: str, notes: str = "")`
  - `LayoutFitResult(bubble_id: str, fits: bool, font_px: int, lines: list[str], max_chars_hint: int, overflow_ratio: float)`
  - `TranslatedBubble(bubble_id: str, bbox: BoundingBox, source_jp: str, translated_en: str, layout: LayoutFitResult, used_vision_fallback: bool = False)`
  - `ToolCallRecord(step: int, tool_name: str, arguments: dict, output_summary: str, error: str | None = None, duration_ms: int = 0)`
  - `AgentTrace(page_hash: str, steps_taken: int, tool_calls: list[ToolCallRecord], escalated_bubbles: list[str], prompt_tokens: int, completion_tokens: int, stop_reason: str)`
  - `PageTranslationResult(page_hash: str, series_id: str, page_index: int, image_width: int, image_height: int, bubbles: list[TranslatedBubble], trace: AgentTrace, cache_hit: bool = False)`
  - `Storage(db_path: Path)` with `upsert_glossary(entry)`, `lookup_glossary(series_id, query)`, `append_page_history(series_id, page_index, lines)`, `get_recent_history(series_id, limit=3)`, `get_cached_translation(page_hash, series_id)`, `put_cached_translation(result)`.

- [ ] **Step 1: Write the failing test**

```python
def test_glossary_history_and_cache_roundtrip(tmp_path):
    store = Storage(tmp_path / "state.sqlite3")
    store.upsert_glossary(GlossaryEntry("one-piece", "海賊王", "Pirate King", "title", "Consistent epithet"))
    hits = store.lookup_glossary("one-piece", "海賊")
    assert len(hits) == 1 and hits[0].en_term == "Pirate King"

    store.append_page_history("one-piece", 1, ["I'm gonna be King of the Pirates!"])
    store.append_page_history("one-piece", 2, ["Set sail!"])
    recent = store.get_recent_history("one-piece", limit=1)
    assert recent == [(2, ["Set sail!"])]

    result = PageTranslationResult(
        page_hash="abc123",
        series_id="one-piece",
        page_index=2,
        image_width=800,
        image_height=1200,
        bubbles=[],
        trace=AgentTrace("abc123", 1, [], [], 10, 5, "completed"),
    )
    store.put_cached_translation(result)
    loaded = store.get_cached_translation("abc123", "one-piece")
    assert loaded is not None and loaded.cache_hit is True and loaded.image_width == 800
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_storage.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'manga_agent'`.

- [ ] **Step 3: Create `pyproject.toml`, `src/manga_agent/__init__.py`, `src/manga_agent/models.py`, and `src/manga_agent/storage.py`**

Configure SQLite WAL mode with `PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;` and primary keys `(series_id, jp_term)` on `glossary_entries` and `(page_hash, series_id)` on `translation_cache`.
Configure `[tool.setuptools.package-data]` in `pyproject.toml` with `manga_agent = ["data/*.json"]` so the bundled JMdict core lexicon installs cleanly.
Ensure `get_cached_translation` returns a `PageTranslationResult` copy with `cache_hit=True`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_storage.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/manga_agent/__init__.py src/manga_agent/models.py src/manga_agent/storage.py tests/test_storage.py
git commit -m "feat: add core data models and SQLite WAL storage"
```

---

### Task 2: Deterministic Bubble Layout Solver and Local Japanese Dictionary

**Files:**
- Create: `src/manga_agent/layout.py`
- Create: `src/manga_agent/dictionary.py`
- Create: `src/manga_agent/data/jmdict_core.json`
- Test: `tests/test_layout_and_dict.py`

**Interfaces:**
- Consumes: `BoundingBox`, `LayoutFitResult` from `manga_agent.models`.
- Produces:
  - `fit_text_to_bubble(bubble_id: str, bbox: BoundingBox, text: str, min_font_px: int = 11, max_font_px: int = 22, padding_ratio: float = 0.12) -> LayoutFitResult`
  - `JMdictLookup(lexicon_path: Path | None = None)` with `.lookup(term: str, limit: int = 5) -> list[dict]` returning entries with `kanji`, `reading`, `glosses`, `notes`.

- [ ] **Step 1: Write the failing test**

```python
def test_layout_fits_short_text_and_flags_overflow_on_narrow_bubble():
    narrow = BoundingBox(x=10, y=10, width=70, height=110)
    ok = fit_text_to_bubble("b1", narrow, "Watch out!")
    assert ok.fits is True and 11 <= ok.font_px <= 22

    too_long = fit_text_to_bubble("b2", narrow, "This extraordinarily verbose translation cannot possibly fit inside a tiny speech bubble cleanly.")
    assert too_long.fits is False
    assert too_long.overflow_ratio > 1.0
    assert too_long.max_chars_hint < len("This extraordinarily verbose translation cannot possibly fit inside a tiny speech bubble cleanly.")

def test_jmdict_lookup_handles_honorifics_slang_and_unknown_terms():
    lex = JMdictLookup()
    hits = lex.lookup("先輩")
    assert any("senpai" in g.lower() or "senior" in g.lower() for h in hits for g in h["glosses"])
    assert lex.lookup("存在しない造語XYZ") == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_layout_and_dict.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `layout.py`, `dictionary.py`, and seed `data/jmdict_core.json`**

In `layout.py`, compute usable width/height after `padding_ratio`, approximate proportional glyph width (`0.56 * font_px`) and line height (`1.28 * font_px`), binary-search/step down from `max_font_px` to `min_font_px` using greedy word wrapping (breaking overly long single tokens safely), and compute `max_chars_hint` at `min_font_px`.
Seed `data/jmdict_core.json` with at least 80 common manga terms, honorifics, pronouns, Kansai-ben particles, and SFX onomatopoeia (e.g., `ゴゴゴ`, `ドキドキ`, `先輩`, `お前`, `俺`, `ワシ`, `やばい`).

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_layout_and_dict.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/manga_agent/layout.py src/manga_agent/dictionary.py src/manga_agent/data/jmdict_core.json tests/test_layout_and_dict.py
git commit -m "feat: add deterministic bubble layout solver and Japanese dictionary lookup"
```

---

### Task 3: Bubble Detector, RTL Reading-Order Sorter, and OCR Layer

**Files:**
- Create: `src/manga_agent/detector.py`
- Create: `src/manga_agent/ocr.py`
- Test: `tests/test_detector_and_ocr.py`

**Interfaces:**
- Consumes: `BoundingBox`, `DetectedBubble`, `OcrCandidate` from `manga_agent.models`; `PIL.Image`.
- Produces:
  - `sort_bubbles_rtl(boxes: list[BoundingBox], page_width: int, page_height: int) -> list[DetectedBubble]`
  - `BubbleDetector` protocol + `ConnectedComponentDetector` (deterministic Pillow bright-region speech-bubble detector for offline/no-GPU use) + `StaticDetector` (test helper).
  - `OcrEngine` protocol + `classify_ocr_candidate(bubble_id: str, text: str, confidence: float, confidence_threshold: float = 0.72) -> OcrCandidate` + `MangaOcrEngine` (lazy optional `manga-ocr` import) + `MockOcrEngine`.

- [ ] **Step 1: Write the failing test**

```python
def test_rtl_sort_preserves_right_to_left_order_with_wide_spanning_narration():
    # Top wide narration banner, then right column (top -> bottom), then left column (top -> bottom)
    wide_top = BoundingBox(50, 20, 700, 90)
    right_upper = BoundingBox(520, 160, 200, 180)
    right_lower = BoundingBox(500, 420, 200, 180)
    left_upper = BoundingBox(80, 180, 200, 180)
    left_lower = BoundingBox(90, 440, 200, 180)

    ordered = sort_bubbles_rtl([left_lower, right_lower, left_upper, wide_top, right_upper], 800, 1200)
    centers = [b.bbox.center() for b in ordered]
    assert centers == [
        wide_top.center(),
        right_upper.center(),
        right_lower.center(),
        left_upper.center(),
        left_lower.center(),
    ]

def test_classify_ocr_flags_low_confidence_garbage_and_sfx():
    low = classify_ocr_candidate("b1", "何??#", 0.45)
    assert low.needs_vision_fallback is True
    sfx = classify_ocr_candidate("b2", "ゴゴゴゴ", 0.91)
    assert sfx.is_sfx is True and sfx.needs_vision_fallback is True
    clean = classify_ocr_candidate("b3", "早く行こう！", 0.94)
    assert clean.needs_vision_fallback is False and clean.is_sfx is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_detector_and_ocr.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `detector.py` and `ocr.py`**

In `sort_bubbles_rtl`, partition bubbles into horizontal strip tiers when a wide spanning box (`width >= 0.6 * page_width`) separates regions vertically; within each tier, cluster columns right-to-left by x-overlap/right-edge and sort top-to-bottom within each column.
In `classify_ocr_candidate`, flag `needs_vision_fallback=True` when `confidence < confidence_threshold`, text is empty or high non-Japanese symbol ratio, or katakana SFX repetition matches.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_detector_and_ocr.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/manga_agent/detector.py src/manga_agent/ocr.py tests/test_detector_and_ocr.py
git commit -m "feat: add RTL bubble sorter, detector protocol, and OCR escalation classifier"
```

---

### Task 4: Provider-Agnostic LLM/VLM Client

**Files:**
- Create: `src/manga_agent/providers.py`
- Test: `tests/test_providers.py`

**Interfaces:**
- Consumes: `httpx`, `os`, `json`, `base64`.
- Produces:
  - `ProviderToolCall(call_id: str, name: str, arguments: dict)`
  - `LLMResponse(content: str, tool_calls: list[ProviderToolCall], prompt_tokens: int, completion_tokens: int, raw_error: str | None = None)`
  - `LLMProvider` protocol: `complete(messages: list[dict], tools: list[dict] | None = None, images: list[dict] | None = None) -> LLMResponse`
  - `OpenAICompatibleProvider`, `GeminiProvider`, `OllamaProvider`, `MockLLMProvider`
  - `build_provider_from_env(env: dict[str, str] | None = None) -> LLMProvider`.

- [ ] **Step 1: Write the failing test**

```python
def test_build_provider_from_env_selects_mock_and_validates_missing_keys():
    provider = build_provider_from_env({"MANGA_AGENT_PROVIDER": "mock"})
    resp = provider.complete([{"role": "user", "content": "hello"}])
    assert isinstance(resp, LLMResponse)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_provider_from_env({"MANGA_AGENT_PROVIDER": "openai"})

def test_mock_provider_replays_tool_calls_and_final_response():
    scripted = [
        LLMResponse("", [ProviderToolCall("c1", "jmdict_lookup", {"word": "先輩"})], 40, 12),
        LLMResponse('{"translations": [{"bubble_id": "b1", "text": "Senpai!"}]}', [], 80, 20),
    ]
    mock = MockLLMProvider(scripted)
    first = mock.complete([{"role": "user", "content": "translate"}])
    second = mock.complete([{"role": "user", "content": "continue"}])
    assert first.tool_calls[0].name == "jmdict_lookup"
    assert "Senpai!" in second.content
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_providers.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/manga_agent/providers.py`**

Implement clean HTTP request/response adapters for OpenAI-compatible (`/v1/chat/completions`), Gemini (`generateContent` with `functionDeclarations` + inline base64 PNG), and Ollama (`/api/chat` with `tools` + `images`), each parsing tool calls and token usage safely.
Default to `MockLLMProvider` only when `MANGA_AGENT_PROVIDER=mock`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_providers.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/manga_agent/providers.py tests/test_providers.py
git commit -m "feat: add provider-agnostic LLM and VLM client adapters"
```

---

### Task 5: Typed Agent Tool Registry and Validators

**Files:**
- Create: `src/manga_agent/tools.py`
- Test: `tests/test_tools.py`

**Interfaces:**
- Consumes: `Storage` (`storage.py`), `JMdictLookup` (`dictionary.py`), `fit_text_to_bubble` (`layout.py`), `DetectedBubble` (`models.py`), `PIL.Image`.
- Produces:
  - `ToolContext(series_id: str, page_index: int, image: Image.Image, bubbles_by_id: dict[str, DetectedBubble], storage: Storage, dictionary: JMdictLookup)`
  - `ToolRegistry(ctx: ToolContext)` with `.schemas() -> list[dict]` and `.execute(name: str, arguments: dict) -> tuple[dict, str | None, dict | None]` returning `(json_result, error_message, optional_image_attachment)`.
  - Supported tools: `inspect_panel_crop`, `glossary_lookup`, `glossary_upsert`, `get_recent_page_context`, `jmdict_lookup`, `check_bubble_fit`.

- [ ] **Step 1: Write the failing test**

```python
def test_tool_registry_executes_crop_glossary_fit_and_rejects_bad_args(tmp_path):
    img = Image.new("RGB", (400, 600), "white")
    bubble = DetectedBubble("b1", BoundingBox(20, 20, 80, 120), order_index=0)
    ctx = ToolContext("s1", 1, img, {"b1": bubble}, Storage(tmp_path / "db.sqlite"), JMdictLookup())
    reg = ToolRegistry(ctx)

    res, err, attachment = reg.execute("inspect_panel_crop", {"bubble_id": "b1", "context_margin_px": 20})
    assert err is None and attachment is not None and attachment["mime_type"] == "image/png"

    res, err, _ = reg.execute("check_bubble_fit", {"bubble_id": "b1", "english_text": "Run!"})
    assert err is None and res["fits"] is True

    _, err, _ = reg.execute("unknown_tool", {})
    assert err is not None and "unknown tool" in err.lower()

    _, err, _ = reg.execute("glossary_upsert", {"jp_term": "剣"})  # missing en_term
    assert err is not None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_tools.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/manga_agent/tools.py`**

Validate required parameters and types strictly before invoking handlers; clamp crop bounding boxes to image dimensions; return compact structured JSON results capped to 4000 chars so tool outputs cannot blow up context.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_tools.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/manga_agent/tools.py tests/test_tools.py
git commit -m "feat: add typed agent tool registry with schema validation and panel cropper"
```

---

### Task 6: Bounded Hybrid Translation Agent Runtime

**Files:**
- Create: `src/manga_agent/agent.py`
- Test: `tests/test_agent.py`

**Interfaces:**
- Consumes: `Storage`, `BubbleDetector`, `OcrEngine`, `JMdictLookup`, `LLMProvider`, `ToolRegistry`, `fit_text_to_bubble`, `models`.
- Produces:
  - `AgentConfig(max_steps: int = 8, max_total_tokens: int = 16000, confidence_threshold: float = 0.72, max_duplicate_calls: int = 2)`
  - `MangaTranslationAgent(provider: LLMProvider, storage: Storage, detector: BubbleDetector, ocr_engine: OcrEngine, dictionary: JMdictLookup, config: AgentConfig | None = None)`
  - `.translate_page(image_bytes: bytes, series_id: str, page_index: int = 0, force_refresh: bool = False) -> PageTranslationResult`.

- [ ] **Step 1: Write the failing test**

```python
def test_agent_fast_path_and_cache_hit(tmp_path):
    # Clean high-confidence bubble resolves in 1 LLM call, second call hits SQLite cache
    ...
    assert first.cache_hit is False and first.trace.steps_taken == 1
    assert second.cache_hit is True and len(mock_provider.calls) == 1

def test_agent_escalates_low_ocr_and_repairs_overflow_via_tools(tmp_path):
    # Low-confidence bubble triggers inspect_panel_crop; verbose draft overflows narrow bubble and triggers check_bubble_fit -> concise rewrite
    ...
    tool_names = [tc.tool_name for tc in result.trace.tool_calls]
    assert "inspect_panel_crop" in tool_names
    assert "check_bubble_fit" in tool_names
    assert result.bubbles[0].layout.fits is True
    assert result.bubbles[0].used_vision_fallback is True

def test_agent_recovers_from_invalid_tool_and_stops_on_duplicate_loop(tmp_path):
    # Provider emits repeated identical invalid/looping tool call; agent terminates cleanly at max_steps/loop_guard
    ...
    assert result.trace.stop_reason in {"loop_guard", "max_steps"}
    assert result.trace.steps_taken <= 4
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_agent.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/manga_agent/agent.py`**

Compute SHA-256 hash of `image_bytes` and return cached `PageTranslationResult` unless `force_refresh=True`.
Run detector + RTL sort + OCR classifier; run fast-path batch prompt for all bubbles; inspect every returned translation with `fit_text_to_bubble` and collect escalated bubbles (low OCR confidence, SFX, or `fits=False`); if any escalated bubbles exist, enter the bounded tool-calling loop with duplicate-call detection, malformed-JSON recovery, and strict `max_steps`/`max_total_tokens` enforcement; persist page history and cache result before returning.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_agent.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/manga_agent/agent.py tests/test_agent.py
git commit -m "feat: implement hybrid fast-path and tool-calling manga translation agent"
```

---

### Task 7: Local HTTP Backend Server and CLI Entrypoint

**Files:**
- Create: `src/manga_agent/server.py`
- Create: `src/manga_agent/cli.py`
- Test: `tests/test_server.py`

**Interfaces:**
- Consumes: `MangaTranslationAgent`, `build_provider_from_env`, `Storage`, `ConnectedComponentDetector`, `MangaOcrEngine`, `JMdictLookup`.
- Produces:
  - `create_server(agent: MangaTranslationAgent, host: str = "127.0.0.1", port: int = 8787, max_payload_bytes: int = 12_000_000) -> ThreadingHTTPServer`
  - Endpoints:
    - `GET /health` -> `200 {"status": "ok", "version": "0.1.0"}`
    - `POST /translate` (`{"image_base64": "...", "series_id": "...", "page_index": 0, "force_refresh": false}`) -> `200 PageTranslationResult JSON`, `400` on invalid JSON/base64/image, `413` on oversized payload.
    - `GET /glossary/<series_id>` and `POST /glossary/<series_id>` -> inspect/manage per-series glossary entries.
  - CLI (`manga-agent serve --host 127.0.0.1 --port 8787 --db ~/.manga-agent/state.sqlite3`).

- [ ] **Step 1: Write the failing test**

```python
def test_server_health_translate_cache_and_payload_guards(tmp_path):
    # Spin up ThreadingHTTPServer on port 0 with mock agent
    assert health.status_code == 200 and health.json()["status"] == "ok"
    assert ok_resp.status_code == 200 and ok_resp.json()["cache_hit"] is False
    assert cached_resp.status_code == 200 and cached_resp.json()["cache_hit"] is True
    assert bad_b64.status_code == 400 and "error" in bad_b64.json()
    assert oversized.status_code == 413 and "error" in oversized.json()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_server.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/manga_agent/server.py` and `src/manga_agent/cli.py`**

Use `http.server.ThreadingHTTPServer` with strict `Content-Length` enforcement before reading body, deduplicated in-flight request locking per `(page_hash, series_id)` so concurrent prefetch requests share work cleanly, CORS headers allowing `moz-extension://` origins, and JSON error envelopes with zero raw tracebacks.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_server.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/manga_agent/server.py src/manga_agent/cli.py tests/test_server.py
git commit -m "feat: add local HTTP server with payload guards and CLI entrypoint"
```

---

### Task 8: Firefox WebExtension Overlay UI, Prefetch Queue, and Tests

**Files:**
- Create: `extension/manifest.json`
- Create: `extension/lib/overlay_math.js`
- Create: `extension/background.js`
- Create: `extension/content.js`
- Create: `extension/overlay.css`
- Create: `extension/popup.html`
- Create: `extension/popup.js`
- Create: `README.md`
- Test: `extension/tests/overlay_math.test.mjs`

**Interfaces:**
- Consumes: Local backend `http://127.0.0.1:8787/health` and `POST /translate`.
- Produces:
  - Firefox Manifest V3 extension (`browser_specific_settings.gecko.id = "manga-translator-agent@local"`).
  - Pure ES module `extension/lib/overlay_math.js` exporting:
    - `scaleBubbleToDisplay(bbox, naturalWidth, naturalHeight, displayWidth, displayHeight) -> {left, top, width, height, fontScale}`
    - `selectPrefetchTargets(imageDescriptors, currentIndex, lookahead = 2) -> list`
    - `deriveSeriesIdFromUrl(urlString) -> string`
  - Content script rendering non-destructive `.mta-bubble-overlay` boxes aligned to each manga `<img>`, honoring `Alt+T` toggle and speculative prefetch.

- [ ] **Step 1: Write the failing test**

```javascript
import test from "node:test";
import assert from "node:assert/strict";
import { scaleBubbleToDisplay, selectPrefetchTargets, deriveSeriesIdFromUrl } from "../lib/overlay_math.js";

test("scaleBubbleToDisplay maps natural coordinates to responsive viewport size", () => {
  const scaled = scaleBubbleToDisplay({ x: 100, y: 200, width: 200, height: 300 }, 1000, 1500, 500, 750);
  assert.deepEqual(scaled, { left: 50, top: 100, width: 100, height: 150, fontScale: 0.5 });
});

test("selectPrefetchTargets picks next N untranslated manga images and skips icons", () => {
  const imgs = [
    { id: "icon", width: 48, height: 48, translated: false },
    { id: "p1", width: 800, height: 1200, translated: true },
    { id: "p2", width: 800, height: 1200, translated: false },
    { id: "p3", width: 800, height: 1200, translated: false },
    { id: "p4", width: 800, height: 1200, translated: false },
  ];
  const targets = selectPrefetchTargets(imgs, 1, 2);
  assert.deepEqual(targets.map((t) => t.id), ["p2", "p3"]);
});

test("deriveSeriesIdFromUrl produces stable slug without chapter query noise", () => {
  assert.equal(deriveSeriesIdFromUrl("https://example.com/manga/chainsaw-man/ch-12?page=3"), "chainsaw-man");
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `node --test extension/tests/overlay_math.test.mjs`
Expected: FAIL with `ERR_MODULE_NOT_FOUND`.

- [ ] **Step 3: Implement Firefox WebExtension files and `README.md`**

Validate `extension/manifest.json` parses cleanly and declares `manifest_version: 3`, `browser_specific_settings.gecko`, `host_permissions: ["http://127.0.0.1/*"]`, and `activeTab`/`storage` permissions.
Implement `content.js` using `ResizeObserver` so overlays stay pinned when the browser window resizes, plus `Alt+T` keyboard toggle and clean error badge if the local backend is offline.
Write concise `README.md` documenting setup, env vars, loading temporary add-on in Firefox `about:debugging`, and architecture.

- [ ] **Step 4: Run all Python and Firefox extension tests**

Run: `.venv/bin/pytest -q && node --test extension/tests/overlay_math.test.mjs`
Expected: PASS (0 failures).

- [ ] **Step 5: Commit**

```bash
git add extension README.md
git commit -m "feat: add Firefox WebExtension overlay UI, prefetch logic, and README"
```

---

### Task 9: Real Firefox End-to-End Browser Verification

**Files:**
- Create: `tests/e2e/fixtures/reader.html`
- Create: `tests/e2e/test_firefox_extension.py`

**Interfaces:**
- Consumes: `create_server` (`server.py`), `MangaTranslationAgent` (`agent.py`), `extension/` directory, real `/usr/bin/firefox`, `selenium` (`webdriver.Firefox` with `driver.install_addon(..., temporary=True)`).
- Produces:
  - Representative local vertical/page manga reader HTML page (`reader.html`) serving a crisp generated Japanese manga page PNG with two speech bubbles.
  - Automated E2E test (`tests/e2e/test_firefox_extension.py`) verifying real Firefox extension loading, live image capture -> `127.0.0.1` backend translation -> `.mta-bubble-overlay` DOM alignment within `<= 6px` of expected scaled coordinates -> `Alt+T` toggle hiding and restoring overlays -> zero page/extension console errors, while saving verification screenshots (`e2e_translated.png`, `e2e_original_toggled.png`) in `tmp_path` (or `MANGA_E2E_SCREENSHOT_DIR` when set).

- [ ] **Step 1: Write the failing E2E test**

```python
def test_real_firefox_loads_extension_translates_aligns_and_toggles(tmp_path):
    # Start local reader HTTP fixture server + live manga-agent backend on ephemeral localhost ports
    # Launch headless /usr/bin/firefox via Selenium, install extension/ as temporary add-on
    # Configure backend URL via reader/popup storage or query param, open reader.html
    # Assert .mta-bubble-overlay elements appear with translated English text aligned within <= 6px of scaled bubble bbox
    # Send Alt+T keyboard event and assert overlays hide (original Japanese visible); send Alt+T again and assert overlays return
    assert len(overlays) == 2
    assert max_alignment_error_px <= 6.0
    assert hidden_after_toggle is True
    assert visible_after_second_toggle is True
```

- [ ] **Step 2: Run E2E test to verify it fails**

Run: `.venv/bin/pytest tests/e2e/test_firefox_extension.py -v`
Expected: FAIL before fixture/test harness is wired.

- [ ] **Step 3: Implement `tests/e2e/fixtures/reader.html` and `tests/e2e/test_firefox_extension.py`**

Serve a realistic multi-page manga reader layout (header bar + vertical stacked `<img>` manga pages with CSS responsive scaling so coordinate mapping is genuinely exercised).
Configure `extension/content.js` to read an optional `data-mta-backend` test override or `browser.storage.local` backend URL cleanly so real Firefox tests hit the ephemeral test server port without mutating extension source files.

- [ ] **Step 4: Run real Firefox E2E test and full suite**

Run: `.venv/bin/pytest -q && node --test extension/tests/overlay_math.test.mjs`
Expected: PASS (0 failures, including real Firefox E2E).

- [ ] **Step 5: Commit**

```bash
git add tests/e2e/fixtures/reader.html tests/e2e/test_firefox_extension.py extension/content.js
git commit -m "test: add real Firefox WebExtension E2E capture, alignment, and toggle verification"
```

---

## Templars Next Execution Blueprint

- **Delivery mode:** `shared_codebase` targeting `refs/templars/delivered/manga-translator-agent`.
- **Providers:** `agy` for all implementation tasks; `delegation` granted to read-only `codex` (`allowed_phases: ["verification", "review"]`, `max_children: 1`, `max_depth: 1`).
- **Task DAG:**
  1. `task-1-storage` (no deps) -> owns `pyproject.toml`, `src/manga_agent/__init__.py`, `src/manga_agent/models.py`, `src/manga_agent/storage.py`, `tests/test_storage.py`
  2. `task-2-layout-dict` (depends on `task-1-storage`) -> owns `src/manga_agent/layout.py`, `src/manga_agent/dictionary.py`, `src/manga_agent/data/jmdict_core.json`, `tests/test_layout_and_dict.py`
  3. `task-3-detector-ocr` (depends on `task-1-storage`) -> owns `src/manga_agent/detector.py`, `src/manga_agent/ocr.py`, `tests/test_detector_and_ocr.py`
  4. `task-4-providers` (depends on `task-1-storage`) -> owns `src/manga_agent/providers.py`, `tests/test_providers.py`
  5. `task-5-tools` (depends on `task-2-layout-dict`, `task-3-detector-ocr`) -> owns `src/manga_agent/tools.py`, `tests/test_tools.py`
  6. `task-6-agent` (depends on `task-4-providers`, `task-5-tools`) -> owns `src/manga_agent/agent.py`, `tests/test_agent.py`
  7. `task-7-server` (depends on `task-6-agent`) -> owns `src/manga_agent/server.py`, `src/manga_agent/cli.py`, `tests/test_server.py`
  8. `task-8-firefox-ext` (depends on `task-7-server`) -> owns `extension/manifest.json`, `extension/lib/overlay_math.js`, `extension/background.js`, `extension/content.js`, `extension/overlay.css`, `extension/popup.html`, `extension/popup.js`, `extension/tests/overlay_math.test.mjs`, `README.md`
  9. `task-9-firefox-e2e` (depends on `task-8-firefox-ext`) -> owns `tests/e2e/fixtures/reader.html`, `tests/e2e/test_firefox_extension.py`, `extension/content.js`
- **Mandatory Acceptance Checks (`acceptance.json`):**
  - `pytest-unit`: `.venv/bin/pytest -q --ignore=tests/e2e`
  - `extension-tests`: `node --test extension/tests/overlay_math.test.mjs`
  - `firefox-e2e`: `.venv/bin/pytest tests/e2e/test_firefox_extension.py -v`
  - `manifest-valid`: Python check verifying `extension/manifest.json` has `manifest_version == 3` and `browser_specific_settings.gecko.id`
