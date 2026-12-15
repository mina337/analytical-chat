"""Just enough Markdown for insight text: paragraphs, bullet lists, **bold** and *italic*, HTML-escaped."""

from __future__ import annotations

import html
import re

BOLD = re.compile(r"\*\*(.+?)\*\*")
ITALIC = re.compile(r"(?<!\*)\*(?!\*)(.+?)\*")


def to_html(text: str) -> str:
    blocks, bullets = [], []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("- ", "• ", "* ")):
            bullets.append(f"<li>{_inline(stripped[2:])}</li>")
            continue
        if bullets:
            blocks.append(f"<ul>{''.join(bullets)}</ul>")
            bullets = []
        if stripped:
            blocks.append(f"<p>{_inline(stripped)}</p>")
    if bullets:
        blocks.append(f"<ul>{''.join(bullets)}</ul>")
    return "".join(blocks)


def _inline(text: str) -> str:
    return ITALIC.sub(r"<em>\1</em>", BOLD.sub(r"<strong>\1</strong>", html.escape(text)))
