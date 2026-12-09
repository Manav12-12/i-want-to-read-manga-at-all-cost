"""Command-line entry point for the loopback translation server."""

import argparse
from pathlib import Path

from .agent import MangaTranslationAgent
from .detector import ConnectedComponentDetector
from .dictionary import JMdictLookup
from .ocr import MangaOcrEngine, MockOcrEngine
from .providers import MockLLMProvider, build_provider_from_env
from .server import create_server
from .storage import Storage


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="manga-agent")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Start the local translation server")
    serve.add_argument("--host", choices=["127.0.0.1"], default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8787)
    serve.add_argument("--db", type=Path, default=Path("~/.manga-agent/state.sqlite3"))
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        serve.error("--port must be between 0 and 65535")
    try:
        provider = build_provider_from_env()
    except ValueError as exc:
        serve.error(str(exc))

    try:
        with Storage(args.db.expanduser()) as storage:
            ocr = MockOcrEngine() if isinstance(provider, MockLLMProvider) else MangaOcrEngine()
            agent = MangaTranslationAgent(
                provider, storage, ConnectedComponentDetector(), ocr, JMdictLookup(),
            )
            with create_server(agent, args.host, args.port) as server:
                print(f"Serving on http://{args.host}:{server.server_port}", flush=True)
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
