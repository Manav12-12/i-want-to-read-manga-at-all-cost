"""Loopback HTTP API for the manga translation agent."""

import base64
import json
import re
from concurrent.futures import Future
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from threading import Lock
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from PIL import Image

from . import __version__
from .agent import MangaTranslationAgent
from .models import GlossaryEntry, PageTranslationResult
from .storage import compute_page_hash

_ALLOWED_ORIGIN = re.compile(r"moz-extension://[a-zA-Z0-9-]+|http://127\.0\.0\.1(?::[0-9]{1,5})?")


class _RequestError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def create_server(
    agent: MangaTranslationAgent,
    host: str = "127.0.0.1",
    port: int = 8787,
    max_payload_bytes: int = 12_000_000,
) -> ThreadingHTTPServer:
    """Create a loopback server. The caller owns its lifetime."""
    if host != "127.0.0.1":
        raise ValueError("host must be 127.0.0.1")
    if max_payload_bytes <= 0:
        raise ValueError("max_payload_bytes must be positive")

    flights: dict[tuple[str, str], Future[PageTranslationResult]] = {}
    flights_lock = Lock()

    def translate_page(
        image_bytes: bytes, series_id: str, page_index: int, force_refresh: bool,
    ) -> PageTranslationResult:
        # Validate the image in isolation so a provider failure is a server error.
        try:
            with Image.open(BytesIO(image_bytes)) as image:
                limit = Image.MAX_IMAGE_PIXELS
                if limit is not None and image.width * image.height > limit:
                    raise _RequestError(400, "Image dimensions are too large")
                image.load()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            raise _RequestError(400, "Invalid image") from exc
        return agent.translate_page(image_bytes, series_id, page_index, force_refresh)

    def translate_once(image_bytes: bytes, series_id: str, page_index: int) -> PageTranslationResult:
        key = series_id, compute_page_hash(image_bytes)
        with flights_lock:
            flight = flights.get(key)
            leader = flight is None
            if flight is None:
                flight = flights[key] = Future()
        if not leader:
            result = flight.result()
            return replace(result, page_index=page_index, cache_hit=result.is_reusable())

        try:
            try:
                result = translate_page(image_bytes, series_id, page_index, False)
            finally:
                # Retire the flight before waking waiters so a retry starts fresh.
                with flights_lock:
                    del flights[key]
        except BaseException as exc:
            flight.set_exception(exc)
            raise
        flight.set_result(result)
        return result

    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def end_headers(self) -> None:
            self.send_header("Vary", "Origin")
            origin = self.headers.get("Origin", "")
            if _ALLOWED_ORIGIN.fullmatch(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
            super().end_headers()

        def _respond(self, status: int, payload: object) -> None:
            body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            lengths = self.headers.get_all("Content-Length", [])
            if (self.headers.get("Transfer-Encoding") is not None
                    or len(lengths) != 1 or not re.fullmatch(r"[0-9]+", lengths[0])):
                raise _RequestError(400, "Expected a valid Content-Length")
            length_digits = lengths[0].lstrip("0") or "0"
            limit_digits = str(max_payload_bytes)
            if (len(length_digits), length_digits) > (len(limit_digits), limit_digits):
                raise _RequestError(413, "Payload too large")
            length = int(length_digits)
            try:
                body = self.rfile.read(length)
                if len(body) != length:
                    raise _RequestError(400, "Incomplete request body")
                payload = json.loads(body.decode("utf-8"), parse_constant=_reject_json_constant)
            except TimeoutError as exc:
                raise _RequestError(408, "Request body timed out") from exc
            except (ValueError, RecursionError) as exc:
                raise _RequestError(400, "Invalid JSON body") from exc
            if not isinstance(payload, dict):
                raise _RequestError(400, "Expected a JSON object")
            return payload

        def _translate(self) -> dict[str, Any]:
            payload = self._read_json()
            series_id = payload.get("series_id")
            page_index = payload.get("page_index", 0)
            force_refresh = payload.get("force_refresh", False)
            encoded = payload.get("image_base64")
            if not isinstance(series_id, str) or not series_id.strip():
                raise _RequestError(400, "series_id must be a nonempty string")
            if type(page_index) is not int or not 0 <= page_index < 2**63:
                raise _RequestError(400, "page_index must be a nonnegative 64-bit integer")
            if not isinstance(force_refresh, bool):
                raise _RequestError(400, "force_refresh must be a boolean")
            if not isinstance(encoded, str) or not encoded:
                raise _RequestError(400, "image_base64 must be a nonempty string")
            try:
                image_bytes = base64.b64decode(encoded, validate=True)
            except ValueError as exc:
                raise _RequestError(400, "Invalid base64 image") from exc

            if force_refresh:
                result = translate_page(image_bytes, series_id, page_index, True)
            else:
                result = translate_once(image_bytes, series_id, page_index)
            # Keep the legacy result fields and HTTP 200 for partial translations.
            outcome = "complete" if result.is_reusable() else "incomplete"
            return {**result.to_dict(), "status": outcome}

        def _glossary(self, series_id: str, query: str) -> dict[str, Any]:
            if self.command == "GET":
                search = parse_qs(query).get("q", [""])[0]
                entries = agent.storage.lookup_glossary(series_id, search)
                return {"entries": [entry.to_dict() for entry in entries]}

            payload = self._read_json()
            jp_term = payload.get("jp_term")
            en_term = payload.get("en_term")
            category = payload.get("category")
            notes = payload.get("notes", "")
            if not all(isinstance(value, str) and value.strip()
                       for value in (jp_term, en_term, category)):
                raise _RequestError(400, "jp_term, en_term, and category must be nonempty strings")
            if not isinstance(notes, str):
                raise _RequestError(400, "notes must be a string")
            entry = GlossaryEntry(series_id, jp_term, en_term, category, notes)
            agent.storage.upsert_glossary(entry)
            return {"entry": entry.to_dict()}

        def _dispatch(self) -> None:
            try:
                origin = self.headers.get("Origin")
                if (self.command == "POST" and origin is not None
                        and not _ALLOWED_ORIGIN.fullmatch(origin)):
                    raise _RequestError(403, "Origin is not allowed")
                url = urlsplit(self.path)
                series_id = re.fullmatch(r"/glossary/([^/]+)", url.path)
                if self.command == "GET" and url.path == "/health":
                    payload = {"status": "ok", "version": __version__}
                elif self.command == "POST" and url.path == "/translate":
                    payload = self._translate()
                elif series_id:
                    payload = self._glossary(unquote(series_id[1], errors="strict"), url.query)
                else:
                    raise _RequestError(404, "Endpoint not found")
            except _RequestError as exc:
                self._respond(exc.status, {"error": str(exc)})
            except UnicodeError:
                self._respond(400, {"error": "Invalid Unicode in request"})
            except Exception as exc:
                self.log_error("Request failed (%s)", type(exc).__name__)
                self._respond(500, {"error": "Internal server error"})
            else:
                self._respond(200, payload)

        do_GET = _dispatch
        do_POST = _dispatch

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.end_headers()

    return ThreadingHTTPServer((host, port), Handler)
