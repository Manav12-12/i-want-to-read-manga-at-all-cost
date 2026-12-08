# Manga Translator Agent Engineering Guidelines

Read `docs/implementation-plan.md` carefully before implementing your assigned task.
Work strictly within your task's `owned_paths` and never modify protected files (`WORKFLOW.md`, `acceptance.json`, `plan.json`, `AGENTS.md`, `docs/implementation-plan.md`).
Run Python tests with `/home/sugoi/Projects/manga-translator-agent/.venv/bin/python -m pytest -q` (with `PYTHONPATH=src` if not installed editable) and Firefox extension helper tests with `node --test extension/tests/overlay_math.test.mjs`.
All unit tests MUST run offline with zero API keys and zero external network calls.
Real Firefox E2E tests launch headless `/usr/bin/firefox` via Selenium against local ephemeral `127.0.0.1` servers only.
Keep code clean, typed, simple, and free of em dashes (use plain `-` instead).
