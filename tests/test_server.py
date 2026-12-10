import base64
import json
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from io import BytesIO
from threading import Event, Thread
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image, ImageDraw

from manga_agent import cli, server as server_module
from manga_agent.agent import MangaTranslationAgent
from manga_agent.detector import StaticDetector
from manga_agent.dictionary import JMdictLookup
from manga_agent.models import BoundingBox, PageTranslationResult
from manga_agent.ocr import MockOcrEngine
from manga_agent.providers import LLMResponse, MockLLMProvider, OllamaProvider
from manga_agent.server import create_server
from manga_agent.storage import Storage


@pytest.fixture
def backend(tmp_path):
    provider = MockLLMProvider([
        LLMResponse('{"translations":[{"bubble_id":"b1","text":"Run!"}]}'),
    ])
    with BytesIO() as buffer:
        Image.new("RGB", (100, 120), "white").save(buffer, format="PNG")
        payload = {
            "image_base64": base64.b64encode(buffer.getvalue()).decode(),
            "series_id": "series",
        }
    with Storage(tmp_path / "state.sqlite3") as storage:
        agent = MangaTranslationAgent(
            provider, storage, StaticDetector([BoundingBox(10, 10, 60, 100)]),
            MockOcrEngine({"b1": ("走れ！", 0.95)}), JMdictLookup(),
        )
        with create_server(agent, port=0, max_payload_bytes=1024) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                with httpx.Client(
                    base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False,
                ) as client:
                    yield client, payload, provider
            finally:
                server.shutdown()
                thread.join()


def test_server_health_translate_cache_and_payload_guards(backend):
    client, payload, provider = backend
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "version": "0.1.0"}

    first = client.post("/translate", json=payload)
    assert first.status_code == 200
    assert first.json()["bubbles"][0]["translated_en"] == "Run!"
    assert first.json()["cache_hit"] is False
    assert first.json()["status"] == "complete"

    cached = client.post("/translate", json={**payload, "page_index": 2})
    assert cached.status_code == 200
    assert cached.json()["cache_hit"] is True
    assert cached.json()["page_index"] == 2
    assert len(provider.calls) == 1

    for bad in (b"{", b"[]", b'{"extra":NaN}', b'{"series_id":"s","image_base64":"%%"}',
                b'{"series_id":"s","image_base64":"bm90IGFuIGltYWdl"}'):
        response = client.post("/translate", content=bad)
        assert response.status_code == 400
        assert "error" in response.json()

    oversized = client.post("/translate", content=b"x" * 1025)
    assert oversized.status_code == 413
    assert "error" in oversized.json()


def test_incomplete_translation_can_be_retried(backend, monkeypatch):
    client, payload, provider = backend
    complete = provider.complete
    monkeypatch.setattr(provider, "complete", lambda *args, **kwargs: LLMResponse("{}"))

    first = client.post("/translate", json=payload)
    assert first.status_code == 200
    partial = first.json()
    assert partial["status"] == "incomplete"
    assert partial["cache_hit"] is False
    assert partial["trace"]["stop_reason"] in {"max_steps", "max_total_tokens"}
    assert partial["bubbles"][0]["source_jp"] == "走れ！"
    assert partial["bubbles"][0]["translated_en"] == ""

    monkeypatch.setattr(provider, "complete", complete)
    retry = client.post("/translate", json=payload)
    assert retry.status_code == 200
    assert retry.json()["status"] == "complete"
    assert retry.json()["cache_hit"] is False
    assert retry.json()["bubbles"][0]["translated_en"] == "Run!"

    cached = client.post("/translate", json=payload).json()
    assert cached["status"] == "complete"
    assert cached["cache_hit"] is True


@pytest.mark.parametrize("outcome", ["complete", "incomplete", "error"])
def test_concurrent_duplicates_share_translation(backend, monkeypatch, outcome):
    client, payload, provider = backend
    provider_entered = Event()
    waiter_joined = Event()
    complete = provider.complete

    class ObservedFlight(Future[PageTranslationResult]):
        def result(self, timeout: float | None = None) -> PageTranslationResult:
            waiter_joined.set()
            return super().result(timeout)

    monkeypatch.setattr(server_module, "Future", ObservedFlight)

    def complete_with_overlap(*args, **kwargs):
        if not provider.calls:
            provider_entered.set()
            assert waiter_joined.wait(timeout=5)
        if outcome == "error" and not provider.calls:
            provider.calls.append({"messages": args[0]})
            raise RuntimeError("Provider failure")
        if outcome == "incomplete":
            provider.calls.append({"messages": args[0]})
            return LLMResponse("{}")
        return complete(*args, **kwargs)

    monkeypatch.setattr(provider, "complete", complete_with_overlap)

    leader_payload = {**payload, "page_index": 3}
    waiter_payload = {**payload, "page_index": 9}
    retry_payload = {**payload, "page_index": 12}

    with ThreadPoolExecutor(max_workers=2) as executor:
        leader = executor.submit(client.post, "/translate", json=leader_payload, timeout=10)
        assert provider_entered.wait(timeout=5)
        waiter = executor.submit(client.post, "/translate", json=waiter_payload, timeout=10)
        results = [response.result(timeout=10) for response in (leader, waiter)]
    status_code = 500 if outcome == "error" else 200
    assert all(result.status_code == status_code for result in results)
    first, second = [response.json() for response in results]
    if outcome == "error":
        assert first == second == {"error": "Internal server error"}
        assert len(provider.calls) == 1
        retry = client.post("/translate", json=retry_payload)
        assert retry.status_code == 200
        retry_body = retry.json()
        assert retry_body["status"] == "complete"
        assert retry_body["page_index"] == 12
        assert retry_body["cache_hit"] is False
        assert retry_body["bubbles"][0]["translated_en"] == "Run!"
        assert len(provider.calls) == 2
    else:
        assert first["status"] == second["status"] == outcome
        assert first["page_index"] == 3
        assert second["page_index"] == 9
        assert first["cache_hit"] is False
        assert second["cache_hit"] is (outcome == "complete")
        assert {**first, "page_index": 9, "cache_hit": second["cache_hit"]} == second
        calls = first["trace"]["steps_taken"]
        assert len(provider.calls) == calls
        monkeypatch.setattr(provider, "complete", complete)
        retry = client.post("/translate", json=retry_payload)
        assert retry.status_code == 200
        retry_body = retry.json()
        assert retry_body["status"] == "complete"
        assert retry_body["page_index"] == 12
        assert retry_body["cache_hit"] is (outcome == "complete")
        assert retry_body["bubbles"][0]["translated_en"] == "Run!"
        assert len(provider.calls) == calls + (1 if outcome == "incomplete" else 0)


def test_glossary_and_cors(backend):
    client, _, _ = backend
    route = "/glossary/series%20one"
    entry = {"jp_term": "剣", "en_term": "Sword", "category": "item"}
    assert client.post(route, json=entry).status_code == 200
    assert client.get(route).json()["entries"] == [
        {**entry, "series_id": "series one", "notes": ""},
    ]
    assert client.get("/glossary/other").json()["entries"] == []

    for origin in ("moz-extension://fixture-id", "http://127.0.0.1:9000"):
        response = client.options("/translate", headers={
            "Origin": origin, "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
        assert response.status_code == 204
        assert response.headers["Access-Control-Allow-Origin"] == origin
        assert "POST" in response.headers["Access-Control-Allow-Methods"]
        assert "Content-Type" in response.headers["Access-Control-Allow-Headers"]
    denied = client.get("/health", headers={"Origin": "http://127.0.0.1.example"})
    assert "Access-Control-Allow-Origin" not in denied.headers


def test_cli_text_only_manga_ocr_escalates_plausible_dialogue(tmp_path, monkeypatch):
    requests = []

    def respond(request):
        payload = json.loads(request.content)
        requests.append(payload)
        message = {"content": '{"translations":[{"bubble_id":"b1","text":"Are you OK?"}]}'}
        if len(requests) == 2:
            message = {"tool_calls": [{"function": {
                "name": "inspect_panel_crop", "arguments": {"bubble_id": "b1"},
            }}]}
        elif len(requests) == 3:
            assert payload["messages"][-1]["images"]
            message = {"content": '{"translations":[{"bubble_id":"b1","text":"You OK?"}]}'}
        return httpx.Response(200, json={
            "message": message, "prompt_eval_count": 100, "eval_count": 20,
        })

    provider = OllamaProvider(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(cli, "build_provider_from_env", lambda: provider)
    crops = []

    class TextOnlyMangaOcr:
        def __call__(self, crop):
            crops.append(crop.size)
            return "大丈夫ですか？"

    monkeypatch.setitem(sys.modules, "manga_ocr", SimpleNamespace(MangaOcr=TextOnlyMangaOcr))
    page = Image.new("RGB", (400, 600), "black")
    draw = ImageDraw.Draw(page)
    draw.ellipse((220, 90, 345, 260), fill="white")
    draw.rectangle((265, 130, 280, 215), fill="black")
    with BytesIO() as buffer:
        page.save(buffer, format="PNG")
        payload = {"image_base64": base64.b64encode(buffer.getvalue()).decode(), "series_id": "s"}

    results = []

    def make_server(*args):
        server = create_server(*args)

        def serve_one():
            server.timeout = 5
            thread = Thread(target=server.handle_request)
            thread.start()
            try:
                with httpx.Client(trust_env=False) as client:
                    response = client.post(f"http://127.0.0.1:{server.server_port}/translate", json=payload)
                assert response.status_code == 200
                results.append(response.json())
            finally:
                thread.join(timeout=5)

        monkeypatch.setattr(server, "serve_forever", serve_one)
        return server

    monkeypatch.setattr(cli, "create_server", make_server)
    assert cli.main(["serve", "--port", "0", "--db", str(tmp_path / "cli.sqlite")]) == 0
    assert len(crops) == 1 and len(requests) == 3
    assert all(request["options"]["num_predict"] > 0 for request in requests)
    result = results[0]
    assert result["trace"]["escalated_bubbles"] == ["b1"]
    assert result["trace"]["stop_reason"] == "completed"
    assert result["trace"]["prompt_tokens"] == 300
    assert result["bubbles"][0]["used_vision_fallback"] is True
    assert result["bubbles"][0]["translated_en"] == "You OK?"
