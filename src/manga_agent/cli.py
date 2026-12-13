"""Command-line entry point for i-want-to-read-manga-at-all-cost."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from .agent import MangaTranslationAgent
from .detector import ConnectedComponentDetector
from .dictionary import JMdictLookup
from .ocr import MangaOcrEngine, MockOcrEngine
from .providers import MockLLMProvider, build_provider_from_env
from .server import create_server
from .storage import Storage


def _find_extension_manifest() -> Path | None:
    candidates = [
        Path.cwd() / "extension" / "manifest.json",
        Path(__file__).resolve().parents[2] / "extension" / "manifest.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _cmd_doctor(env: dict[str, str]) -> int:
    print("i-want-to-read-manga-at-all-cost doctor")
    print(f"  Python:     {sys.version.split()[0]}")
    provider_name = env.get("MANGA_AGENT_PROVIDER", "").strip().lower() or "(not set - pass --provider)"
    print(f"  Provider:   {provider_name}")
    if provider_name in {"openai", "gemini", "ollama", "mock"}:
        try:
            build_provider_from_env(env)
            print("  Auth/Env:   OK")
        except ValueError as exc:
            print(f"  Auth/Env:   MISSING ({exc})")
    ocr_engine = MangaOcrEngine(fallback_on_missing=True)
    has_manga_ocr = False
    try:
        import manga_ocr  # noqa: F401
        has_manga_ocr = True
    except ImportError:
        has_manga_ocr = False
    print(f"  Local OCR:  {'manga-ocr installed' if has_manga_ocr else 'not installed (run: uv sync --locked --extra local-ocr)'}")
    firefox_bin = shutil.which("firefox")
    print(f"  Firefox:    {firefox_bin or 'not found on PATH'}")
    manifest = _find_extension_manifest()
    print(f"  Extension:  {manifest if manifest else 'not found in cwd/package root'}")
    if not has_manga_ocr and ocr_engine.unavailable:
        pass
    print("\nQuick start:")
    print("  1. manga-agent serve --provider mock   # or --provider gemini / openai / ollama")
    if manifest:
        print(f"  2. In Firefox open about:debugging#/runtime/this-firefox -> Load Temporary Add-on -> {manifest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="manga-agent",
        description="Local tool-calling Japanese-to-English manga translation backend (i-want-to-read-manga-at-all-cost).",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="Start the local loopback translation server")
    serve.add_argument("--host", choices=["127.0.0.1"], default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8787)
    serve.add_argument("--db", type=Path, default=Path("~/.manga-agent/state.sqlite3"))
    serve.add_argument(
        "--provider",
        choices=["openai", "gemini", "ollama", "mock"],
        default=None,
        help="Translation LLM provider (overrides MANGA_AGENT_PROVIDER).",
    )
    serve.add_argument(
        "--model",
        default=None,
        help="Model name override (overrides MANGA_AGENT_MODEL).",
    )

    commands.add_parser("doctor", help="Check Python, local OCR, provider config, Firefox, and extension paths")

    args = parser.parse_args(argv)
    env = dict(os.environ)

    if args.command == "doctor":
        return _cmd_doctor(env)

    if not 0 <= args.port <= 65535:
        serve.error("--port must be between 0 and 65535")

    if args.provider:
        env["MANGA_AGENT_PROVIDER"] = args.provider
    if args.model:
        env["MANGA_AGENT_MODEL"] = args.model

    try:
        if args.provider or args.model:
            provider = build_provider_from_env(env)
        else:
            provider = build_provider_from_env()
    except ValueError as exc:
        serve.error(str(exc))

    try:
        db_path = args.db.expanduser()
        with Storage(db_path) as storage:
            ocr = MockOcrEngine() if isinstance(provider, MockLLMProvider) else MangaOcrEngine()
            agent = MangaTranslationAgent(
                provider, storage, ConnectedComponentDetector(), ocr, JMdictLookup(),
            )
            with create_server(agent, args.host, args.port) as server:
                print(f"Serving on http://{args.host}:{server.server_port}", flush=True)
                provider_label = env.get("MANGA_AGENT_PROVIDER", "custom")
                ocr_label = "mock" if isinstance(ocr, MockOcrEngine) else "manga-ocr (lazy)"
                print(f"Provider: {provider_label} | OCR: {ocr_label} | DB: {db_path}", flush=True)
                manifest = _find_extension_manifest()
                if manifest:
                    print(f"Firefox extension: about:debugging#/runtime/this-firefox -> {manifest}", flush=True)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
    except OSError as exc:
        serve.error(str(exc))
    finally:
        close = getattr(provider, "close", None)
        if close is not None:
            close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
