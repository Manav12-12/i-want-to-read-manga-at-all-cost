# i-want-to-read-manga-at-all-cost

Translate Japanese manga pages into English right inside your Mozilla Firefox reader with pixel-aligned speech-bubble overlays, instant original-text toggle, and a local tool-calling Python backend.
There is no remote proxy server sitting between you and your reader: the Firefox extension captures images in your browser, sends them to `127.0.0.1` on your machine, runs bubble detection, Japanese OCR, and bounded agentic translation locally, and renders responsive overlays over the original bubbles.

## Why This Exists

Reading untranslated Japanese manga usually means either waiting for scanlations or running slow, blind full-page machine translation that garbles right-to-left reading order, misreads hand-drawn SFX, breaks on recurring character names, and overflows speech bubbles.
`i-want-to-read-manga-at-all-cost` solves those problems with a hybrid pipeline:

```mermaid
flowchart LR
    A[Firefox Reader Page] --> B[Cross-Origin Image Capture + Next-Page Prefetch]
    B --> C[Local Loopback Server 127.0.0.1:8787]
    C --> D[Connected-Component Bubble Detector + RTL Reading Order]
    D --> E[Local Manga OCR + Confidence / SFX Classifier]
    E --> F[Fast-Path Batch Translator]
    F -->|Low OCR / SFX / Overflow / Unseen Term| G[Bounded Tool-Calling Escalation]
    G -->|crop_vision / lookup_dictionary / query_glossary / check_bubble_fit| F
    F --> H[SQLite Page Cache + Series Glossary]
    H --> I[Responsive Overlays + Alt+T Toggle + Explicit Retry]
```

## Key Features

- **Fast-path + tool-calling escalation**: Clean dialogue bubbles translate in a single fast LLM batch pass.
  Only uncertain bubbles (low OCR confidence, katakana SFX, garbled symbols, or text that overflows its speech bubble) trigger bounded tool calls (`crop_vision`, `lookup_dictionary`, `query_glossary`, `save_glossary`, `check_bubble_fit`).
- **Right-to-left manga reading order**: The connected-component detector sorts speech bubbles right-to-left and top-to-bottom while handling wide spanning narration boxes without scrambling columns.
- **Pixel-aligned responsive overlays**: Overlays are positioned from the page's natural pixel dimensions and continuously rescaled via `ResizeObserver` when you zoom or resize Firefox.
- **Instant original Japanese toggle (`Alt+T`)**: Press `Alt+T` at any time to hide English overlays and inspect the original Japanese art and text, then press `Alt+T` again to restore them.
- **Graceful partial-failure recovery**: If a page partially fails translation, verified bubbles remain rendered while unresolved bubbles preserve the original Japanese and show a clear retry badge for explicit manual retry (never entering infinite retry loops or falsely marking incomplete pages as finished).
- **Series consistency & caching**: A local SQLite WAL store (`~/.manga-agent/state.sqlite3`) caches translations by `(series_id, sha256(image_bytes))`, deduplicates concurrent in-flight requests, and stores per-series character/term glossaries and recent page context.
- **Provider-agnostic**: Works with Google Gemini, OpenAI (or any OpenAI-compatible API), local Ollama vision models, or a zero-key offline `mock` mode.

## Quick Start (2 Minutes)

### 1. Install with `uv`

Requirements: Python 3.11+, [`uv`](https://docs.astral.sh/uv/), and Mozilla Firefox.

```bash
git clone git@github.com:Manav12-12/i-want-to-read-manga-at-all-cost.git
cd i-want-to-read-manga-at-all-cost

# Standard install (fast, works immediately with --provider mock or cloud vision)
uv sync --locked

# Recommended for real Japanese manga: include local manga-ocr
uv sync --locked --extra local-ocr
```

Optional standalone global CLI install (lets you run `manga-agent` from any directory without `uv run`):

```bash
uv tool install --editable .
```

Check your environment with one command:

```bash
uv run --locked manga-agent doctor
```

### 2. Start the Local Backend

Choose any provider right on the command line (or via environment variables):

```bash
# Offline demo / smoke test (zero API keys, zero network calls)
uv run --locked manga-agent serve --provider mock

# Google Gemini (fast + strong vision)
export GEMINI_API_KEY="your-key"
uv run --locked manga-agent serve --provider gemini

# OpenAI (or OpenAI-compatible endpoint)
export OPENAI_API_KEY="your-key"
uv run --locked manga-agent serve --provider openai

# 100% local Ollama vision model (default: qwen2.5vl:7b)
uv run --locked manga-agent serve --provider ollama
```

The server binds strictly to `http://127.0.0.1:8787` (never exposed on `0.0.0.0`) and prints the exact path to `extension/manifest.json` on startup.

### 3. Load the Firefox Extension

1. Open Firefox and navigate to `about:debugging#/runtime/this-firefox`.
2. Click **Load Temporary Add-on...** and select `extension/manifest.json` inside this repository.
3. Open any manga reader page (or reload a page that is already open).
4. Click the extension toolbar icon to configure:
   - **Local backend URL** (default: `http://127.0.0.1:8787`)
   - **Series ID** (leave blank to auto-derive from the reader URL for consistent glossaries)
   - **Prefetch upcoming pages** (translates up to 2 upcoming pages in the background)
5. Press **`Alt+T`** on any translated page to toggle between English overlays and original Japanese.

Note: Temporary Firefox add-ons unload when Firefox restarts, so repeat Step 2 after restarting Firefox.

## Provider Configuration Reference

| `--provider` / `MANGA_AGENT_PROVIDER` | Required / Optional Env Vars | Default Model |
| --- | --- | --- |
| `gemini` | `GEMINI_API_KEY`, optional `GEMINI_BASE_URL` | `gemini-2.5-flash` |
| `openai` | `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` | `gpt-4o-mini` |
| `ollama` | Optional `OLLAMA_BASE_URL` (default `http://127.0.0.1:11434`) | `qwen2.5vl:7b` |
| `mock` | None (uses `MockOcrEngine` and `MockLLMProvider`) | `mock` |

Pass `--model <MODEL>` or set `MANGA_AGENT_MODEL` to override the default model for any provider.
Pass `--port <PORT>` and `--db <PATH>` to `manga-agent serve` to customize the port or SQLite database path.

## Local HTTP API

The loopback server (`src/manga_agent/server.py`) exposes a small, CORS-restricted JSON API (`moz-extension://` and `http://127.0.0.1` origins only, 12 MB payload cap):

- `GET /health`: Health check and backend version.
- `POST /translate`: Accepts `{image_base64, series_id, page_index, force_refresh}` and returns `{status, bubbles, page_hash, cache_hit, ...}` with natural pixel coordinates (`x, y, width, height`), original Japanese text, English translation, font size hints, and escalation metadata.
- `GET /glossary?series_id=...` & `POST /glossary`: Inspect or add per-series character/term glossary entries.

## Project Structure

```text
├── extension/
│   ├── manifest.json               # Firefox Manifest V3 extension definition
│   ├── background.js               # Cross-origin authenticated image fetch + backend bridge
│   ├── content.js                  # Page observer, overlay rendering, ResizeObserver, Alt+T, retry UI
│   ├── lib/overlay_math.js         # Coordinate scaling, prefetch candidate selection, series slugger
│   ├── popup.html / popup.js       # Toolbar configuration UI
│   ├── overlay.css                 # Bubble overlay and retry badge styling
│   └── tests/overlay_math.test.mjs # Node.js unit tests for extension geometry and helpers
├── src/manga_agent/
│   ├── cli.py                      # `manga-agent serve` and `manga-agent doctor` CLI
│   ├── server.py                   # Loopback HTTP server with singleflight deduplication & guards
│   ├── agent.py                    # Fast-path + bounded tool-calling translation orchestrator
│   ├── detector.py                 # Connected-component speech bubble detector + RTL sorter
│   ├── ocr.py                      # MangaOcrEngine, MockOcrEngine, and SFX/confidence classifier
│   ├── tools.py                    # Tool registry: crop_vision, lookup_dictionary, glossary, check_bubble_fit
│   ├── dictionary.py               # Offline bundled JMdict core + SFX lookup
│   ├── layout.py                   # Bubble bounding-box text-fit estimation and wrapping
│   ├── providers.py                # OpenAI, Gemini, Ollama, and Mock tool-calling adapters
│   ├── storage.py                  # SQLite WAL page cache, series glossary, and recent context
│   └── models.py                   # Typed dataclasses for bubbles, OCR, tool traces, and results
└── tests/
    ├── test_*.py                   # Offline backend unit & integration tests
    └── e2e/test_firefox_extension.py # Real headless Firefox + Selenium WebExtension E2E suite
```

## Running Tests

All backend unit tests, Node.js extension tests, and real headless Firefox E2E tests run completely offline:

```bash
# Full Python suite (unit + integration + real Firefox WebExtension E2E)
uv run --locked pytest -q

# Fast Python unit tests only (skip Firefox browser launch)
uv run --locked pytest -q --ignore=tests/e2e

# Firefox WebExtension JavaScript helper tests
node --test extension/tests/overlay_math.test.mjs
```

## Privacy & Safety Notes

- The backend binds exclusively to `127.0.0.1` and validates image dimensions and payload size before decoding.
- Cloud providers (`openai`, `gemini`) receive extracted OCR text and may receive cropped bubble/panel images when the agent escalates via `crop_vision`.
- For 100% local offline translation with zero data leaving your machine, run `--provider ollama` with `--extra local-ocr`.
