# Manga Translator Agent

A Firefox extension displays English translations over Japanese manga bubbles using a local Python backend.

## Run the backend

With Python 3.11 or newer, create a virtual environment and install the package.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
MANGA_AGENT_PROVIDER=mock manga-agent serve
```

The mock provider and OCR let you exercise the workflow without API keys or external requests.
The server listens on `127.0.0.1:8787` and stores translations, glossary entries, and page history in `~/.manga-agent/state.sqlite3`.
Use `--port` and `--db` on `manga-agent serve` to change those defaults.

For real translation, install the optional OCR dependencies with `pip install -e '.[local-ocr]'` and set the provider before starting the server.

| `MANGA_AGENT_PROVIDER` | Provider settings |
| --- | --- |
| `openai` | `OPENAI_API_KEY` and optional `OPENAI_BASE_URL` |
| `gemini` | `GEMINI_API_KEY` and optional `GEMINI_BASE_URL` |
| `ollama` | Optional `OLLAMA_BASE_URL` (defaults to `http://127.0.0.1:11434`) |
| `mock` | No credentials |

Set `MANGA_AGENT_MODEL` to override the provider's default model.
Cloud providers receive OCR text and may receive cropped panels during vision inspection.

## Load the Firefox extension

1. Open `about:debugging#/runtime/this-firefox`.
2. Choose **Load Temporary Add-on** and select `extension/manifest.json`.
3. Open a reader page or reload one that was already open.
4. Use the toolbar popup to set the backend URL, set a series ID, or disable prefetch.
   With the series ID blank, the extension derives it from the reader URL.
5. Press **Alt+T** on the reader to hide the translations and press it again to restore them.

Local reader fixtures can override the popup's backend URL by setting `data-mta-backend` on the HTML element, for example `<html data-mta-backend="http://127.0.0.1:9000">`.
Temporary add-ons must be loaded again after restarting Firefox.

## How it works

The extension captures loaded page images and sends them to the loopback backend at `POST /translate`.
When enabled, prefetch translates up to two upcoming loaded pages in the background.
The backend uses bubble detection, OCR, and a provider-neutral translation agent, escalating difficult bubbles to bounded tool calls for vision, glossary, or layout checks.
Firefox positions the returned text using the original bubble coordinates and updates the overlays as the images resize.

## Tests

```sh
PYTHONPATH=src python -m pytest -q
node --test extension/tests/overlay_math.test.mjs
```
