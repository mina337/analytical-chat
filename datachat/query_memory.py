"""Remember what worked: question → SQL pairs a person confirmed, kept in a JSON-lines file under context/ so they
are versioned with the rest of the context (like WrenAI's queries.yml).

Confirming is done by a person (the 👍 in the app), never by the agent. For a new question the most similar confirmed
answers go into the agent's prompt as worked examples to adapt. Similarity is word overlap: case, accents and common
words are ignored, and a word also matches the start of a longer one."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .catalog_search import MIN_PREFIX, words

SIMILAR_LIMIT = 3
MIN_SIMILARITY = 0.35
PREFIX_CREDIT = 0.5
MAX_EXAMPLE_CHARS = 2500
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "by",
        "de",
        "del",
        "do",
        "does",
        "el",
        "en",
        "es",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "la",
        "las",
        "los",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "per",
        "que",
        "show",
        "the",
        "there",
        "these",
        "this",
        "to",
        "un",
        "una",
        "what",
        "which",
        "with",
        "y",
    ]
)


@dataclass
class Remembered:
    id: str
    question: str
    sql: list[str] = field(default_factory=list)
    dashboard: dict | None = None
    confirmed: str = ""
    source: str = "app"


class QueryMemory:
    def __init__(self, path: Path | str | None):
        self.path = Path(path) if path else None
        self.entries: dict[str, Remembered] = {}
        if self.path and self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    entry = Remembered(**json.loads(line))
                    self.entries[entry.id] = entry

    def remember(self, question: str, trace: list[dict], source: str = "app") -> Remembered | None:
        """Keeps the SQL that worked in an answer's trace; None when the answer ran no successful SQL."""
        sql = [step["args"]["sql"] for step in trace if step.get("tool") == "run_sql" and _succeeded(step)]
        dashboard = next(
            (_dashboard(step["args"]) for step in reversed(trace) if step.get("tool") == "render_dashboard" and _succeeded(step)), None
        )
        if not sql and not dashboard:
            return None
        entry = Remembered(_id(question), question.strip(), sql, dashboard, dt.date.today().isoformat(), source)
        self.entries[entry.id] = entry
        self._save()
        return entry

    def forget(self, entry_id: str) -> bool:
        removed = self.entries.pop(entry_id, None) is not None
        if removed:
            self._save()
        return removed

    def similar(self, question: str, limit: int = SIMILAR_LIMIT) -> list[tuple[float, Remembered]]:
        wanted = _content_words(question)
        scored = [(round(_similarity(wanted, _content_words(entry.question)), 3), entry) for entry in self.entries.values()]
        return sorted([pair for pair in scored if pair[0] >= MIN_SIMILARITY], key=lambda pair: -pair[0])[:limit]

    def prompt_block(self, question: str) -> str:
        """Worked examples for the agent, or "" when nothing similar was confirmed."""
        examples = self.similar(question)
        if not examples:
            return ""
        parts = ["Confirmed answers to similar questions (checked by a person). Adapt them to this question and run your own "
                 "queries; never reuse their numbers:"]  # fmt: skip
        parts += [_example_text(entry)[:MAX_EXAMPLE_CHARS] for _, entry in examples]
        return "\n\n".join(parts)

    def _save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("".join(json.dumps(asdict(entry), ensure_ascii=False) + "\n" for entry in self.entries.values()))


def _succeeded(step: dict) -> bool:
    result = step.get("result") or {}
    return isinstance(result, dict) and "error" not in result and not result.get("errors")


def _dashboard(arguments: dict) -> dict:
    components = [
        dict(id=item.get("id"), type=item.get("type"), sql=item["sql"])
        for row in arguments.get("rows", [])
        for item in row
        if item.get("sql")
    ]
    return dict(title=arguments.get("title", ""), queries=arguments.get("queries") or [], components=components)


def _example_text(entry: Remembered) -> str:
    lines = [f"Q: {entry.question}"]
    lines += [f"SQL: {sql}" for sql in entry.sql]
    if entry.dashboard:
        lines.append(f"Dashboard: {entry.dashboard['title']}")
        lines += [f"  query {query['id']}: {query['sql']}" for query in entry.dashboard["queries"]]
        lines += [f"  {component['type']} {component['id']}: {component['sql']}" for component in entry.dashboard["components"]]
    return "\n".join(lines)


def _similarity(first: set[str], second: set[str]) -> float:
    """Cosine overlap of two word sets, with half credit for a word that starts the other."""
    if not first or not second:
        return 0.0
    matched = sum(1.0 if word in second else PREFIX_CREDIT if _prefix_match(word, second) else 0.0 for word in first)
    return matched / math.sqrt(len(first) * len(second))


def _prefix_match(word: str, others: set[str]) -> bool:
    return len(word) >= MIN_PREFIX and any(
        len(other) >= MIN_PREFIX and (other.startswith(word) or word.startswith(other)) for other in others
    )


def _content_words(text: str) -> set[str]:
    return {word for word in words(text) if word not in STOPWORDS}


def _id(question: str) -> str:
    return "q_" + hashlib.sha1(" ".join(sorted(_content_words(question))).encode()).hexdigest()[:10]
