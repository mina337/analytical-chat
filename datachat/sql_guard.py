from __future__ import annotations

import re

READ_ONLY_START = re.compile(r"(?is)^\s*(with|select|from|values|describe|summarize|show)\b")
WRITE_KEYWORDS = re.compile(
    r"(?i)\b(insert|update|delete|drop|create|alter|copy|attach|detach|install|load|pragma|export|import|set|call|checkpoint|vacuum)\b"
)
STRING_LITERALS = re.compile(r"'(?:[^']|'')*'")
FILE_FUNCTIONS = re.compile(r"(?i)\b(read_\w+|glob|parquet_\w+|sniff_csv)\s*\(")


def read_only_problem(sql: str) -> str | None:
    """Returns why a statement is refused, or None when it is a single read-only query over registered tables."""
    code = STRING_LITERALS.sub("''", sql).strip().rstrip(";")
    if ";" in code:
        return "one statement at a time"
    if not READ_ONLY_START.match(code):
        return "only SELECT / WITH queries are allowed"
    if WRITE_KEYWORDS.search(code):
        return "the query contains a write or admin keyword"
    if FILE_FUNCTIONS.search(code):
        return "query the registered tables, not files"
    return None
