import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Barrier, BrokenBarrierError, Thread

import httpx
import pytest
from PIL import Image

from manga_agent.agent import MangaTranslationAgent
from manga_agent.detector import StaticDetector
from manga_agent.dictionary import JMdictLookup
from manga_agent.models import BoundingBox
from manga_agent.ocr import MockOcrEngine
from manga_agent.providers import LLMResponse, MockLLMProvider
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


def test_concurrent_duplicates_share_translation(backend, monkeypatch):
    client, payload, provider = backend
    concurrent = Barrier(2)
    provider_overlap = Barrier(2)
    complete = provider.complete

    def complete_with_overlap(*args, **kwargs):
        # An unlocked cache miss can enter the provider while the first is still running.
        try:
            provider_overlap.wait(timeout=0.5)
        except BrokenBarrierError:
            pass
        return complete(*args, **kwargs)

    monkeypatch.setattr(provider, "complete", complete_with_overlap)

    # Synchronize the clients so they submit the same page together.
    def request():
        concurrent.wait(timeout=5)
        return client.post("/translate", json=payload)

    with ThreadPoolExecutor(max_workers=2) as executor:
        responses = [executor.submit(request) for _ in range(2)]
        results = [response.result(timeout=5) for response in responses]
    assert all(result.status_code == 200 for result in results)
    assert sorted(result.json()["cache_hit"] for result in results) == [False, True]
    assert len(provider.calls) == 1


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
