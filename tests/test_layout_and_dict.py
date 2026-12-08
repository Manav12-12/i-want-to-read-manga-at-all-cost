from __future__ import annotations

import json
from pathlib import Path

from manga_agent.dictionary import JMdictLookup
from manga_agent.layout import fit_text_to_bubble
from manga_agent.models import BoundingBox, LayoutFitResult


def test_layout_fits_short_text_and_flags_overflow_on_narrow_bubble():
    narrow = BoundingBox(x=10, y=10, width=70, height=110)
    ok = fit_text_to_bubble("b1", narrow, "Watch out!")
    assert isinstance(ok, LayoutFitResult)
    assert ok.bubble_id == "b1"
    assert ok.fits is True
    assert 11 <= ok.font_px <= 22
    assert 0.0 < ok.overflow_ratio <= 1.0
    assert " ".join(ok.lines) == "Watch out!"

    verbose = (
        "This extraordinarily verbose translation cannot possibly fit "
        "inside a tiny speech bubble cleanly."
    )
    too_long = fit_text_to_bubble("b2", narrow, verbose)
    assert too_long.bubble_id == "b2"
    assert too_long.fits is False
    assert too_long.font_px == 11
    assert too_long.overflow_ratio > 1.0
    assert 0 < too_long.max_chars_hint < len(verbose)


def test_layout_prefers_largest_readable_font_without_breaking_short_words():
    wide = BoundingBox(x=0, y=0, width=260, height=180)
    res = fit_text_to_bubble("b3", wide, "Let's go!")
    assert res.fits is True
    assert res.font_px == 22
    assert res.lines == ["Let's go!"]

    # Narrow bubble should step down font size to keep "Watch" intact rather than splitting it.
    narrow = BoundingBox(x=0, y=0, width=70, height=110)
    res_narrow = fit_text_to_bubble("b4", narrow, "Watch out!")
    assert res_narrow.fits is True
    assert res_narrow.lines == ["Watch", "out!"]


def test_layout_breaks_overly_long_single_token_safely():
    narrow = BoundingBox(x=0, y=0, width=70, height=150)
    token = "Supercalifragilistic"
    res = fit_text_to_bubble("b5", narrow, token)
    assert res.fits is True
    assert res.font_px == 11
    assert "".join(res.lines) == token
    assert len(res.lines) >= 2


def test_layout_handles_empty_text_multiline_and_degenerate_boxes():
    box = BoundingBox(x=0, y=0, width=140, height=120)
    empty = fit_text_to_bubble("b_empty", box, "   \n  ")
    assert empty.fits is True
    assert empty.lines == []
    assert empty.overflow_ratio == 0.0
    assert empty.max_chars_hint > 0

    multiline = fit_text_to_bubble("b_multi", box, "Wait...\nDon't move!")
    assert multiline.fits is True
    assert len(multiline.lines) >= 2

    tiny = BoundingBox(x=0, y=0, width=4, height=4)
    tiny_res = fit_text_to_bubble("b_tiny", tiny, "Hi")
    assert tiny_res.fits is False
    assert tiny_res.overflow_ratio > 1.0
    assert tiny_res.max_chars_hint == 0


def test_layout_max_chars_hint_guides_successful_rewrite():
    narrow = BoundingBox(x=10, y=10, width=70, height=110)
    first = fit_text_to_bubble(
        "b6",
        narrow,
        "There is absolutely no way we can survive this attack if we stay right here!",
    )
    assert first.fits is False
    assert first.max_chars_hint > 0

    # A concise rewrite well within max_chars_hint should fit cleanly.
    rewrite = "We can't survive here! Run!"
    assert len(rewrite) <= first.max_chars_hint
    second = fit_text_to_bubble("b6", narrow, rewrite)
    assert second.fits is True
    assert second.overflow_ratio <= 1.0


def test_jmdict_lookup_loads_at_least_80_entries_and_covers_manga_categories():
    lex = JMdictLookup()
    assert len(lex) >= 80

    # Honorifics
    senpai_hits = lex.lookup("先輩")
    assert any(
        "senpai" in g.lower() or "senior" in g.lower()
        for h in senpai_hits
        for g in h["glosses"]
    )
    assert all(
        {"kanji", "reading", "glosses", "notes"} <= set(h.keys()) for h in senpai_hits
    )

    # Pronouns
    assert len(lex.lookup("俺")) >= 1
    assert len(lex.lookup("お前")) >= 1
    assert len(lex.lookup("ワシ")) >= 1

    # Kansai-ben / particles
    assert len(lex.lookup("ほんま")) >= 1
    assert len(lex.lookup("あかん")) >= 1
    assert len(lex.lookup("やねん")) >= 1

    # SFX and slang
    assert len(lex.lookup("ゴゴゴ")) >= 1
    assert len(lex.lookup("ドキドキ")) >= 1
    assert len(lex.lookup("やばい")) >= 1


def test_jmdict_lookup_handles_kana_variants_elongated_sfx_and_missing_terms():
    lex = JMdictLookup()

    # Hiragana/katakana normalization
    assert lex.lookup("どきどき") == lex.lookup("ドキドキ")
    assert len(lex.lookup("せんぱい")) >= 1

    # Elongated SFX repetition matches base SFX entry
    sfx_hits = lex.lookup("ゴゴゴゴゴ")
    assert len(sfx_hits) >= 1
    assert sfx_hits[0]["reading"] == "ゴゴゴ"

    # Unknown and empty queries return empty list cleanly
    assert lex.lookup("存在しない造語XYZ") == []
    assert lex.lookup("   ") == []
    assert lex.lookup("先輩", limit=0) == []


def test_jmdict_lookup_respects_limit_returns_copies_and_supports_custom_jmdict_json(tmp_path: Path):
    lex = JMdictLookup()
    hits = lex.lookup("ご", limit=2)
    assert len(hits) <= 2

    first = lex.lookup("先輩", limit=1)
    first[0]["glosses"].append("MUTATED")
    second = lex.lookup("先輩", limit=1)
    assert "MUTATED" not in second[0]["glosses"]

    # Custom JMdict-simplified JSON import format
    custom_path = tmp_path / "custom_jmdict.json"
    custom_payload = {
        "words": [
            {
                "kanji": [{"text": "海賊王"}],
                "kana": [{"text": "かいぞくおう"}],
                "sense": [{"gloss": [{"text": "Pirate King"}]}],
            }
        ]
    }
    custom_path.write_text(json.dumps(custom_payload, ensure_ascii=False), encoding="utf-8")

    custom_lex = JMdictLookup(lexicon_path=custom_path)
    assert len(custom_lex) == 1
    custom_hits = custom_lex.lookup("海賊王")
    assert len(custom_hits) == 1
    assert custom_hits[0]["kanji"] == "海賊王"
    assert custom_hits[0]["reading"] == "かいぞくおう"
    assert custom_hits[0]["glosses"] == ["Pirate King"]
