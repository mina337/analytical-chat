"""Finds tables and columns by meaning, as Nao's agent searches its context files: table and column names, their
descriptions, hints, the team's notes and the most common values of each column. Matching ignores case and accents,
a word also matches the start of a longer one (pharm → pharmacy), and an entry that matches every word of the query
counts double, so "postal code" prefers the column described as a postal code."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

WORD = re.compile(r"[a-z0-9]+")
MIN_PREFIX = 4
PREFIX_CREDIT = 0.5
WHOLE_QUERY_BONUS = 1.0
MAX_TEXT = 160
WEIGHTS = {"table": 4.0, "column": 3.0, "description": 2.0, "value": 2.0, "hint": 1.0, "note": 1.0}


@dataclass
class Entry:
    table: str
    column: str
    kind: str
    text: str
    words: frozenset


class CatalogSearch:
    def __init__(self, catalog, context):
        self.entries: list[Entry] = []
        for table in catalog.tables.values():
            self._add(table.name, "", "table", table.name)
            self._add(table.name, "", "description", table.description)
            for hint in table.hints:
                self._add(table.name, "", "hint", hint)
            for paragraph in context.notes(table.name).split("\n\n"):
                self._add(table.name, "", "note", paragraph)
            profiled = {column["name"]: column for column in (context.profile(table.name) or {}).get("columns", [])}
            for column in table.columns:
                self._add(table.name, column.name, "column", column.name.replace("_", " "))
                self._add(table.name, column.name, "description", column.description)
                values = [str(value) for value, _ in profiled.get(column.name, {}).get("top_values", [])]
                self._add(table.name, column.name, "value", ", ".join(values))

    def search(self, query: str, limit: int) -> list[dict]:
        wanted = words(query)
        scored: dict[tuple[str, str], dict] = {}
        for entry in self.entries:
            credits = [_credit(word, entry.words) for word in wanted]
            score = sum(credits) * WEIGHTS[entry.kind] * (1 + WHOLE_QUERY_BONUS if len(wanted) > 1 and all(credits) else 1)
            if score <= 0:
                continue
            hit = scored.setdefault(
                (entry.table, entry.column), dict(table=entry.table, column=entry.column or None, score=0.0, matched=[])
            )
            hit["score"] += score
            hit["matched"].append(f"{entry.kind}: {entry.text[:MAX_TEXT]}")
        ranked = sorted(scored.values(), key=lambda hit: (-hit["score"], hit["table"], hit["column"] or ""))
        return [dict(hit, score=round(hit["score"], 1)) for hit in ranked[:limit]]

    def _add(self, table: str, column: str, kind: str, text: str) -> None:
        if text and text.strip():
            self.entries.append(Entry(table, column, kind, text.strip(), frozenset(words(text))))


def _credit(word: str, words: frozenset) -> float:
    if word in words:
        return 1.0
    if len(word) >= MIN_PREFIX and any(
        candidate.startswith(word) or (len(candidate) >= MIN_PREFIX and word.startswith(candidate)) for candidate in words
    ):
        return PREFIX_CREDIT
    return 0.0


def words(text: str) -> list[str]:
    plain = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().casefold()
    return WORD.findall(plain)
