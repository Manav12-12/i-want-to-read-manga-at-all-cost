from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor

from manga_agent import (
    AgentTrace,
    BoundingBox,
    DetectedBubble,
    GlossaryEntry,
    LayoutFitResult,
    OcrCandidate,
    PageTranslationResult,
    Storage,
    ToolCallRecord,
    TranslatedBubble,
    compute_page_hash,
)


def test_glossary_history_and_cache_roundtrip(tmp_path):
    store = Storage(tmp_path / "state.sqlite3")
    store.upsert_glossary(
        GlossaryEntry("one-piece", "海賊王", "Pirate King", "title", "Consistent epithet")
    )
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
    assert result.cache_hit is False


def test_sqlite_uses_wal_mode(tmp_path):
    db_path = tmp_path / "nested" / "wal.sqlite3"
    store = Storage(db_path)
    try:
        conn = sqlite3.connect(db_path)
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        finally:
            conn.close()
        assert str(mode).lower() == "wal"
    finally:
        store.close()


def test_glossary_upsert_updates_existing_and_isolates_series(tmp_path):
    store = Storage(tmp_path / "glossary.sqlite3")
    store.upsert_glossary(GlossaryEntry("series-a", "先輩", "Senior", "honorific", "v1"))
    store.upsert_glossary(GlossaryEntry("series-a", "先輩", "Senpai", "honorific", "v2"))
    store.upsert_glossary(GlossaryEntry("series-b", "先輩", "Upperclassman", "honorific", "other"))

    hits_a = store.lookup_glossary("series-a", "先輩")
    assert len(hits_a) == 1
    assert hits_a[0].en_term == "Senpai"
    assert hits_a[0].notes == "v2"

    # Empty query lists all entries for the series
    all_b = store.lookup_glossary("series-b", "")
    assert len(all_b) == 1 and all_b[0].en_term == "Upperclassman"

    # Wildcard characters in query are escaped literally
    store.upsert_glossary(GlossaryEntry("series-a", "100%_real", "100% real", "slang"))
    assert len(store.lookup_glossary("series-a", "100%_")) == 1
    assert store.lookup_glossary("series-a", "___") == []


def test_rolling_page_history_order_and_pruning(tmp_path):
    store = Storage(tmp_path / "history.sqlite3", max_history_per_series=3)
    for page_idx in range(1, 6):
        store.append_page_history("s1", page_idx, [f"Line from page {page_idx}"])
    store.append_page_history("s2", 1, ["Other series line"])

    recent = store.get_recent_history("s1", limit=5)
    assert recent == [
        (3, ["Line from page 3"]),
        (4, ["Line from page 4"]),
        (5, ["Line from page 5"]),
    ]
    assert store.get_recent_history("s1", limit=2) == [
        (4, ["Line from page 4"]),
        (5, ["Line from page 5"]),
    ]
    assert store.get_recent_history("s1", limit=0) == []
    assert store.get_recent_history("s2", limit=3) == [(1, ["Other series line"])]


def test_full_translation_result_and_models_roundtrip(tmp_path):
    bbox = BoundingBox(x=10, y=20, width=100, height=200)
    assert bbox.area() == 20000
    assert bbox.center() == (60.0, 120.0)
    assert BoundingBox.from_dict(bbox.to_dict()) == bbox

    detected = DetectedBubble("b1", bbox, order_index=0)
    assert DetectedBubble.from_dict(detected.to_dict()) == detected

    candidate = OcrCandidate("b1", "早く行こう！", 0.95)
    assert OcrCandidate.from_dict(candidate.to_dict()) == candidate

    layout = LayoutFitResult(
        bubble_id="b1",
        fits=True,
        font_px=16,
        lines=["Let's go", "quickly!"],
        max_chars_hint=32,
        overflow_ratio=0.75,
    )
    bubble = TranslatedBubble(
        bubble_id="b1",
        bbox=bbox,
        source_jp="早く行こう！",
        translated_en="Let's go quickly!",
        layout=layout,
        used_vision_fallback=True,
    )
    trace = AgentTrace(
        page_hash=compute_page_hash(b"fake-png-bytes"),
        steps_taken=2,
        tool_calls=[
            ToolCallRecord(
                step=1,
                tool_name="inspect_panel_crop",
                arguments={"bubble_id": "b1", "context_margin_px": 20},
                output_summary="cropped 140x240",
                error=None,
                duration_ms=12,
            )
        ],
        escalated_bubbles=["b1"],
        prompt_tokens=120,
        completion_tokens=45,
        stop_reason="completed",
    )
    result = PageTranslationResult(
        page_hash=trace.page_hash,
        series_id="demo-series",
        page_index=3,
        image_width=900,
        image_height=1400,
        bubbles=[bubble],
        trace=trace,
        cache_hit=False,
    )

    store = Storage(tmp_path / "cache.sqlite3")
    assert store.get_cached_translation(result.page_hash, "demo-series") is None

    store.put_cached_translation(result)
    loaded = store.get_cached_translation(result.page_hash, "demo-series")
    assert loaded is not None
    assert loaded.cache_hit is True
    assert loaded.page_hash == result.page_hash
    assert loaded.bubbles == [bubble]
    assert loaded.trace == trace
    # Different series_id does not collide on the same page_hash
    assert store.get_cached_translation(result.page_hash, "other-series") is None


def test_storage_handles_concurrent_access_safely(tmp_path):
    store = Storage(tmp_path / "concurrent.sqlite3")

    def worker(idx: int) -> bool:
        entry = GlossaryEntry("s-concurrent", f"語{idx}", f"Term {idx}", "noun")
        store.upsert_glossary(entry)
        page_hash = compute_page_hash(f"page-{idx}".encode("utf-8"))
        res = PageTranslationResult(
            page_hash=page_hash,
            series_id="s-concurrent",
            page_index=idx,
            image_width=800,
            image_height=1200,
            bubbles=[],
            trace=AgentTrace(page_hash, 1, [], [], 10, 5, "completed"),
        )
        store.put_cached_translation(res)
        loaded = store.get_cached_translation(page_hash, "s-concurrent")
        return loaded is not None and loaded.cache_hit is True

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(worker, range(16)))
    assert all(outcomes)
    assert len(store.lookup_glossary("s-concurrent", "")) == 16
