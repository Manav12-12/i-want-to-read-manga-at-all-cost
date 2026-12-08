from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

_ELONGATION_CHARS = frozenset({"ー", "ッ", "っ", "!", "！", "?", "？", "…"})


def _to_hiragana(text: str) -> str:
    chars: list[str] = []
    for ch in text:
        code = ord(ch)
        # Katakana block U+30A1..U+30F6 -> Hiragana U+3041..U+3096
        if 0x30A1 <= code <= 0x30F6:
            chars.append(chr(code - 0x60))
        else:
            chars.append(ch)
    return "".join(chars)


def _is_kana_text(text: str) -> bool:
    if not text:
        return False
    for ch in text:
        code = ord(ch)
        is_hiragana = 0x3040 <= code <= 0x309F
        is_katakana = 0x30A0 <= code <= 0x30FF
        if not (is_hiragana or is_katakana or ch in _ELONGATION_CHARS):
            return False
    return True


def _matches_elongated_sfx(query_hira: str, reading_hira: str) -> bool:
    if len(reading_hira) < 2 or len(query_hira) <= len(reading_hira):
        return False
    if not _is_kana_text(query_hira) or not _is_kana_text(reading_hira):
        return False
    if not query_hira.startswith(reading_hira):
        return False
    allowed = set(reading_hira) | _ELONGATION_CHARS
    remainder = query_hira[len(reading_hira) :]
    return all(ch in allowed for ch in remainder)


@dataclass(slots=True, frozen=True)
class _LexiconEntry:
    kanji: str
    reading: str
    glosses: tuple[str, ...]
    notes: str
    aliases: tuple[str, ...]
    search_keys: tuple[str, ...]
    normalized_keys: tuple[str, ...]
    reading_hira: str

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "kanji": self.kanji,
            "reading": self.reading,
            "glosses": list(self.glosses),
            "notes": self.notes,
        }


def _build_entry(
    kanji: str,
    reading: str,
    glosses: list[str],
    notes: str = "",
    aliases: list[str] | None = None,
) -> _LexiconEntry:
    clean_kanji = kanji.strip()
    clean_reading = reading.strip()
    clean_aliases = tuple(a.strip() for a in (aliases or []) if a.strip())
    raw_keys: list[str] = []
    for key in (clean_kanji, clean_reading, *clean_aliases):
        if key and key not in raw_keys:
            raw_keys.append(key)
    norm_keys: list[str] = []
    for key in raw_keys:
        hira = _to_hiragana(key).lower()
        if hira and hira not in norm_keys:
            norm_keys.append(hira)
    return _LexiconEntry(
        kanji=clean_kanji,
        reading=clean_reading,
        glosses=tuple(g.strip() for g in glosses if g.strip()),
        notes=notes.strip(),
        aliases=clean_aliases,
        search_keys=tuple(raw_keys),
        normalized_keys=tuple(norm_keys),
        reading_hira=_to_hiragana(clean_reading).lower(),
    )


def _parse_lexicon_payload(payload: Any) -> list[_LexiconEntry]:
    entries: list[_LexiconEntry] = []

    if isinstance(payload, dict) and "words" in payload and isinstance(payload["words"], list):
        # Optional JMdict-simplified JSON import format
        for word in payload["words"]:
            if not isinstance(word, dict):
                continue
            kanji_forms = [
                str(item["text"])
                for item in word.get("kanji", [])
                if isinstance(item, dict) and item.get("text")
            ]
            kana_forms = [
                str(item["text"])
                for item in word.get("kana", [])
                if isinstance(item, dict) and item.get("text")
            ]
            glosses: list[str] = []
            info_parts: list[str] = []
            for sense in word.get("sense", []):
                if not isinstance(sense, dict):
                    continue
                for gloss in sense.get("gloss", []):
                    if isinstance(gloss, dict) and gloss.get("text"):
                        glosses.append(str(gloss["text"]))
                for info in sense.get("info", []):
                    if isinstance(info, str) and info.strip():
                        info_parts.append(info.strip())
            if not (kanji_forms or kana_forms) or not glosses:
                continue
            primary_kanji = kanji_forms[0] if kanji_forms else ""
            primary_reading = kana_forms[0] if kana_forms else primary_kanji
            aliases = kanji_forms[1:] + kana_forms[1:]
            entries.append(
                _build_entry(
                    kanji=primary_kanji,
                    reading=primary_reading,
                    glosses=glosses,
                    notes="; ".join(info_parts),
                    aliases=aliases,
                )
            )
        return entries

    raw_items: list[Any]
    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, dict) and isinstance(payload.get("entries"), list):
        raw_items = payload["entries"]
    else:
        raise ValueError("Unsupported lexicon JSON structure")

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        kanji = str(item.get("kanji", ""))
        reading = str(item.get("reading", ""))
        raw_glosses = item.get("glosses", [])
        glosses = [str(g) for g in raw_glosses] if isinstance(raw_glosses, list) else []
        notes = str(item.get("notes", ""))
        raw_aliases = item.get("aliases", [])
        aliases = [str(a) for a in raw_aliases] if isinstance(raw_aliases, list) else []
        if not (kanji.strip() or reading.strip()) or not glosses:
            continue
        entries.append(_build_entry(kanji, reading, glosses, notes, aliases))

    return entries


class JMdictLookup:
    """Offline Japanese manga lexicon lookup with optional custom JMdict JSON import."""

    def __init__(self, lexicon_path: Path | str | None = None) -> None:
        raw_text = self._read_lexicon_text(lexicon_path)
        payload = json.loads(raw_text)
        self._entries: list[_LexiconEntry] = _parse_lexicon_payload(payload)
        self._exact_index: dict[str, list[int]] = {}
        self._norm_index: dict[str, list[int]] = {}

        for idx, entry in enumerate(self._entries):
            for key in entry.search_keys:
                self._exact_index.setdefault(key, []).append(idx)
            for key in entry.normalized_keys:
                self._norm_index.setdefault(key, []).append(idx)

    @staticmethod
    def _read_lexicon_text(lexicon_path: Path | str | None) -> str:
        if lexicon_path is not None:
            return Path(lexicon_path).read_text(encoding="utf-8")
        try:
            resource = resources.files("manga_agent").joinpath("data", "jmdict_core.json")
            return resource.read_text(encoding="utf-8")
        except (FileNotFoundError, ModuleNotFoundError):
            fallback = Path(__file__).resolve().parent / "data" / "jmdict_core.json"
            return fallback.read_text(encoding="utf-8")

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, term: str, limit: int = 5) -> list[dict[str, Any]]:
        query = term.strip()
        if not query or limit <= 0:
            return []

        query_norm = _to_hiragana(query).lower()
        scored: dict[int, tuple[int, int]] = {}

        def _record(idx: int, priority: int, length_penalty: int) -> None:
            candidate = (priority, length_penalty)
            existing = scored.get(idx)
            if existing is None or candidate < existing:
                scored[idx] = candidate

        # Tier 0: Exact raw or kana-normalized matches
        for idx in self._exact_index.get(query, ()):
            _record(idx, 0, 0)
        for idx in self._norm_index.get(query_norm, ()):
            _record(idx, 0, 0)

        # Tier 1-3: Elongated SFX, prefix matches, and substring matches
        for idx, entry in enumerate(self._entries):
            if idx in scored:
                continue

            if _matches_elongated_sfx(query_norm, entry.reading_hira):
                _record(idx, 1, abs(len(query_norm) - len(entry.reading_hira)))
                continue

            best_prefix_diff: int | None = None
            best_sub_diff: int | None = None
            for key in entry.normalized_keys:
                if key.startswith(query_norm):
                    diff = len(key) - len(query_norm)
                    if best_prefix_diff is None or diff < best_prefix_diff:
                        best_prefix_diff = diff
                elif len(query_norm) >= 2 and query_norm in key:
                    diff = len(key) - len(query_norm)
                    if best_sub_diff is None or diff < best_sub_diff:
                        best_sub_diff = diff

            if best_prefix_diff is not None:
                _record(idx, 2, best_prefix_diff)
            elif best_sub_diff is not None:
                _record(idx, 3, best_sub_diff)

        ordered = sorted(scored.items(), key=lambda pair: (pair[1][0], pair[1][1], pair[0]))
        return [self._entries[idx].to_public_dict() for idx, _ in ordered[:limit]]
