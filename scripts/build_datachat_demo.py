"""Builds docs/demo/datachat_demo.html: a one-page, self-contained explainer for clients, with what Data Chat is,
how a question becomes a dashboard, a generated story dashboard, and the A2UI messages behind it."""

from __future__ import annotations

import html
import json
from pathlib import Path

from datachat.a2ui import Surface
from datachat.render_html import dashboard_html
from datachat.settings import load_data_settings
from datachat.tools import tools_for

DEMO_DIR = Path(__file__).resolve().parent.parent / "docs" / "demo"
SPEC_FILE = DEMO_DIR / "story_spec_commute.json"
OUTPUT_FILE = DEMO_DIR / "datachat_demo.html"
QUESTION = "Where is Mexico City's economy concentrated?"
SHOWN_COMPONENTS = ("root", "title", "core_jobs", "gap")
SHOWN_KPIS = ("jobs", "core_jobs", "core_residents")
FEATURES = [
    ("Ask anything", "Plain-language questions, from a quick count to open analysis. Every answer comes from a live, "
     "read-only query you can inspect."),
    ("Dashboards as stories", "The headline is the answer, followed by key numbers, a main chart with its insight, "
     "breakdowns, a map, and what to do next."),
    ("No invented numbers", "Text never contains typed figures: it points to query results. Broken queries are "
     "caught and corrected before anything reaches the screen."),
    ("Any data, any front end", "Point it at any folder of tables. Dashboards are emitted with the open A2UI protocol, "
     "so they can be displayed in web apps, mobile apps or your own product."),
]  # fmt: skip
STEPS = [
    ("You ask", "“Build me a dashboard: where is the economy concentrated?”"),
    ("The agent explores", "It reads the data's descriptions and runs read-only SQL to find the story."),
    ("It describes the UI", "A2UI messages: the layout as components, and the data separately."),
    ("Any client renders it", "The chat app, a downloadable page like this one, a web or mobile app."),
]
TRY_ASKING = [
    "How many coffee shops are there in postal code 06700?",
    "Compare the 16 boroughs on residents, businesses and jobs in one dashboard",
    "Which neighbourhoods have the most coffee shops per 1,000 residents?",
    "Show me the pharmacy landscape: chains vs independents",
    "Now the same story for Coyoacán only",
]


def main() -> None:
    settings = load_data_settings()
    tools = tools_for(settings)
    result = tools.call("render_dashboard", json.loads(SPEC_FILE.read_text()))
    if result.data.get("errors"):
        raise SystemExit(f"dashboard has errors: {result.data['errors']}")
    page = dashboard_html(
        result.dashboard, footer="Data: INEGI DENUE 05/2026 and Censo 2020 (open data) · Dashboard generated as A2UI v1.0"
    )
    page = page.replace('<main class="dash">', f'<main class="dash">{_intro()}', 1)
    page = page.replace("<footer>", f"{_behind_the_scenes(result.dashboard)}{_try_asking()}<footer>", 1)
    page = page.replace("</style>", f"{_EXTRA_CSS}</style>", 1)
    OUTPUT_FILE.write_text(page)
    print(f"wrote {OUTPUT_FILE}")


def _intro() -> str:
    features = "".join(f'<div class="card feature"><h3>{name}</h3><p>{text}</p></div>' for name, text in FEATURES)
    steps = "".join(f"<li><strong>{name}</strong><span>{text}</span></li>" for name, text in STEPS)
    return (
        '<header class="intro"><p class="eyebrow">Data Chat · demo</p>'
        '<h1 class="intro-title">Ask anything about your data. Get the answer, or a dashboard built for the question.</h1>'
        '<p class="lede">A conversational analyst on top of your data. Below is a real dashboard it produced from one '
        "question about Mexico City's open business and census data.</p></header>"
        f'<section class="row features">{features}</section>'
        f'<section class="card how"><h3>How a question becomes a dashboard</h3><ol class="steps">{steps}</ol></section>'
        f'<div class="divider"><span>Example · question asked: “{html.escape(QUESTION)}”</span></div>'
    )


def _behind_the_scenes(messages: list[dict]) -> str:
    surface = Surface(messages)
    components = [surface.components[component_id] for component_id in SHOWN_COMPONENTS]
    kpis = {name: round(surface.model["kpi"][name], 3) for name in SHOWN_KPIS}
    excerpt = [
        messages[0],
        {"version": "1.0", "updateComponents": {"surfaceId": "dashboard", "components": [*components, "…"]}},
        {"version": "1.0", "updateDataModel": {"surfaceId": "dashboard", "path": "/", "value": {"kpi": {**kpis, "…": "…"}, "data": "…"}}},
    ]
    code = "\n".join(json.dumps(message, ensure_ascii=False, indent=2) for message in excerpt)
    stats = f"{len(surface.components)} components · {len(surface.model['kpi'])} KPIs · {len(surface.model['data'])} datasets"
    return (
        '<section class="card behind"><h3>Behind the dashboard: the A2UI messages</h3>'
        "<p>The agent doesn't draw pictures or write HTML. It sends a short stream of structured messages: what to create, the "
        "layout (components that refer to data by path), and the data itself. The text says <code>${/kpi/core_jobs|percent}</code>, "
        f"never “36.2%”, so every number traces back to a query. This dashboard: {stats}. Excerpt:</p>"
        f"<pre>{html.escape(code)}</pre></section>"
    )


def _try_asking() -> str:
    items = "".join(f"<li>{html.escape(question)}</li>" for question in TRY_ASKING)
    return f'<section class="card"><h3>Other questions it answers</h3><ul class="asks">{items}</ul></section>'


_EXTRA_CSS = """
.intro{margin:4px 0 22px}.eyebrow{font-size:13px;color:#2a78d6;font-weight:600;margin:0 0 8px}
.intro-title{font-size:34px;max-width:980px}.lede{font-size:16px;color:#52514e;max-width:780px;margin:8px 0 0;line-height:1.5}
.features{margin-bottom:16px}.feature{flex:1 1 0;min-width:220px}.feature p{margin:0;font-size:14px;line-height:1.5;color:#3a3936}
.how{margin-bottom:28px}.steps{list-style:none;counter-reset:s;display:flex;gap:14px;flex-wrap:wrap;padding:0;margin:6px 0 0}
.steps li{counter-increment:s;flex:1 1 200px;display:flex;flex-direction:column;gap:4px;font-size:14px;line-height:1.45}
.steps li::before{content:counter(s);width:26px;height:26px;border-radius:50%;background:#2a78d6;color:#fff;display:grid;
place-items:center;font-weight:600;font-size:13px}.steps span{color:#52514e}
.divider{display:flex;align-items:center;gap:12px;margin:8px 0 22px;color:#52514e;font-size:13px}
.divider::before,.divider::after{content:"";flex:1;border-top:1px solid #dddcd7}
.behind{margin:28px 0 16px}.behind p{font-size:14px;line-height:1.55;color:#3a3936;max-width:900px}
.behind pre{background:#14161a;color:#e6e6e3;border-radius:10px;padding:14px 16px;font-size:12px;line-height:1.5;
overflow:auto;white-space:pre;max-height:520px}.behind code{background:#eef2f7;padding:1px 5px;border-radius:4px;font-size:13px}
.asks{margin:4px 0 0;padding-left:18px;font-size:14.5px;line-height:1.8}
@media (max-width:600px){.intro-title{font-size:26px}}
"""


if __name__ == "__main__":
    main()
