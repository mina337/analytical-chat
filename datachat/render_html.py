"""Renders A2UI dashboard messages as one self-contained HTML page, ready to share. Maps are interactive and load
their tiles from the basemap's server when the page is opened, so they need an internet connection."""

from __future__ import annotations

import html
import json
from dataclasses import dataclass

import plotly.io as pio
from plotly.offline import get_plotlyjs, get_plotlyjs_version

from .a2ui import Surface
from .basemap import DEFAULT_BASEMAP, Basemap
from .figures import component_figures, plot_config
from .markdown_lite import to_html as markdown_html
from .theme import FONT, GRID, SURFACE, TEXT_PRIMARY, TEXT_SECONDARY, TONES

PLOTLY_CDN = "https://cdn.plot.ly/plotly-{version}.min.js"
TABLE_ROWS = 15
_RESIZE_SCRIPT = (
    "window.addEventListener('load',()=>document.querySelectorAll('.js-plotly-plot').forEach(p=>Plotly.Plots.resize(p)));"
    "document.addEventListener('click',e=>{const b=e.target.closest('.tabbed .tab');if(!b)return;const card=b.closest('.tabbed');"
    "const tabs=[...card.querySelectorAll('.tab')],panes=[...card.querySelectorAll('.pane')],i=tabs.indexOf(b);"
    "tabs.forEach((t,j)=>t.classList.toggle('on',j===i));panes.forEach((p,j)=>p.classList.toggle('on',j===i));"
    "panes[i].querySelectorAll('.js-plotly-plot').forEach(p=>Plotly.Plots.resize(p));});"
)

_SWITCH_SCRIPT = (
    "(()=>{const groups=[...document.querySelectorAll('#groups .opt')],tabs=[...document.querySelectorAll('#tabs .opt')];"
    "const state={group:groups[0].dataset.group,tab:tabs[0].dataset.tab};"
    "const fromHash=()=>{const [g,t]=location.hash.slice(1).split('/');if(groups.some(b=>b.dataset.group===g))state.group=g;"
    "if(tabs.some(b=>b.dataset.tab===t))state.tab=t;};"
    "const show=()=>{groups.forEach(b=>b.classList.toggle('on',b.dataset.group===state.group));"
    "tabs.forEach(b=>{b.classList.toggle('on',b.dataset.tab===state.tab);"
    "b.hidden=!document.querySelector(`section.choice[data-group='${state.group}'][data-tab='${b.dataset.tab}']`);});"
    "document.querySelectorAll('section.choice').forEach(s=>{const on=s.dataset.group===state.group&&s.dataset.tab===state.tab;"
    "s.classList.toggle('on',on);if(on)s.querySelectorAll('.js-plotly-plot').forEach(p=>Plotly.Plots.resize(p));});"
    "history.replaceState(null,'',`#${state.group}/${state.tab}`);};"
    "groups.forEach(b=>b.onclick=()=>{state.group=b.dataset.group;show();});"
    "tabs.forEach(b=>b.onclick=()=>{state.tab=b.dataset.tab;show();window.scrollTo({top:0});});"
    "window.addEventListener('hashchange',()=>{fromHash();show();});fromHash();show();})();"
)


def dashboard_html(messages: list[dict], footer: str = "", embed_plotly: bool = True, basemap: Basemap = DEFAULT_BASEMAP) -> str:
    """`embed_plotly` inlines Plotly so charts work without a CDN; False loads it from one. Pass a keyless basemap for pages
    you share: a key in the page is readable by anyone who opens it."""
    surface = Surface(messages)
    a2ui = html.escape(json.dumps(messages, ensure_ascii=False, default=str))
    body = (
        f'<main class="dash">{_dashboard_body(surface, basemap)}<footer>{html.escape(footer)}</footer></main>'
        f'<script type="application/json" id="a2ui-messages">{a2ui}</script>'
    )
    return _page(_title(surface), body, embed_plotly)


def gallery_html(title: str, intro_html: str, dashboards: list[list[dict]], embed_plotly: bool = True,
                 basemap: Basemap = DEFAULT_BASEMAP) -> str:  # fmt: skip
    """Several dashboards on one page with a jump bar, e.g. a set of worked examples."""
    surfaces = [Surface(messages) for messages in dashboards]
    links = "".join(f'<a href="#d{index}">{_nav_label(surface)}</a>' for index, surface in enumerate(surfaces))
    sections = "".join(
        f'<main class="dash" id="d{index}">{_dashboard_body(surface, basemap)}</main>' for index, surface in enumerate(surfaces)
    )
    body = f'<header class="dash">{intro_html}</header><nav class="jump"><div>{links}</div></nav>{sections}'
    return _page(html.escape(title), body, embed_plotly)


@dataclass(frozen=True)
class Choice:
    """One option of a switcher page: a region (group) holding dashboards, one per tab."""

    key: str
    label: str
    intro_html: str = ""
    tabs: tuple[tuple[str, str, list[dict]], ...] = ()


def switcher_html(title: str, intro_html: str, groups: list[Choice], embed_plotly: bool = True,
                  basemap: Basemap = DEFAULT_BASEMAP) -> str:  # fmt: skip
    """Dashboards chosen with two switches, e.g. region × use case: one is shown at a time, and the link (#group/tab)
    opens the same view. Groups share tab keys so switching group keeps the tab."""
    group_buttons = "".join(f'<button class="opt" data-group="{choice.key}">{html.escape(choice.label)}</button>' for choice in groups)
    tab_labels = {key: label for choice in groups for key, label, _ in choice.tabs}
    tab_buttons = "".join(f'<button class="opt" data-tab="{key}">{html.escape(label)}</button>' for key, label in tab_labels.items())
    sections = "".join(
        f'<section class="choice" data-group="{choice.key}" data-tab="{key}">'
        f'<div class="dash group-intro">{choice.intro_html}</div><main class="dash">{_dashboard_body(Surface(messages), basemap)}</main>'
        "</section>"
        for choice in groups
        for key, _, messages in choice.tabs
    )
    switches = f'<div class="switch" id="groups">{group_buttons}</div><div class="switch" id="tabs">{tab_buttons}</div>'
    body = f'<header class="dash">{intro_html}</header><nav class="jump picker"><div>{switches}</div></nav>{sections}'
    return _page(html.escape(title), body, embed_plotly).replace("</body>", f"<script>{_SWITCH_SCRIPT}</script></body>")


def _page(title: str, body: str, embed_plotly: bool) -> str:
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
{_plotly_script(embed_plotly)}<style>{_CSS}</style></head>
<body>{body}<script>{_RESIZE_SCRIPT}</script></body></html>"""


def _dashboard_body(surface: Surface, basemap: Basemap) -> str:
    return "".join(_render(surface, child, basemap) for child in surface.children(surface.root))


def _nav_label(surface: Surface) -> str:
    """The question when the dashboard has one, else its title."""
    question = surface.components.get("question")
    return html.escape(surface.text(question["text"])) if question else _title(surface)


def _title(surface: Surface) -> str:
    return html.escape(surface.text(surface.components.get("title", {}).get("text", "Dashboard")))


def _plotly_script(embed: bool) -> str:
    return f"<script>{get_plotlyjs()}</script>" if embed else f'<script src="{PLOTLY_CDN.format(version=get_plotlyjs_version())}"></script>'


def _render(surface: Surface, component: dict, basemap: Basemap) -> str:
    kind = component["component"]
    if kind == "Row":
        cells = "".join(
            f'<div class="cell" style="flex:{child.get("weight", 1)} 1 0">{_render(surface, child, basemap)}</div>'
            for child in surface.children(component)
        )
        return f'<section class="row">{cells}</section>'
    if kind in ("Chart", "Map"):
        return _figure_card(surface, component, component_figures(surface, component, basemap))
    renderer = {"Text": _text, "Kpi": _kpi, "DataTable": _table, "Insight": _insight}.get(kind)
    return renderer(surface, component) if renderer else ""


def _text(surface: Surface, component: dict) -> str:
    text = surface.text(component["text"])
    variant = component.get("variant", "body")
    if variant == "question":
        return f'<p class="ask">Question</p><h1 class="question">{html.escape(text)}</h1>'
    if variant == "h1":
        return f"<h1>{html.escape(text)}</h1>"
    if variant == "h2":
        return f'<h2 class="answer">{html.escape(text)}</h2>'
    if variant == "caption":
        return f'<p class="subtitle">{html.escape(text)}</p>'
    return f'<div class="card prose">{_heading(component)}{markdown_html(text)}</div>'


def _kpi(surface: Surface, component: dict) -> str:
    caption = surface.text(component.get("caption", ""))
    return (
        f'<div class="card kpi"><div class="kpi-label">{html.escape(component["label"])}</div>'
        f'<div class="kpi-value">{html.escape(surface.kpi_text(component))}</div>'
        f"{f'<div class=kpi-caption>{html.escape(caption)}</div>' if caption else ''}{_explanation(surface, component)}</div>"
    )


def _table(surface: Surface, component: dict) -> str:
    frame = surface.frame(component).head(TABLE_ROWS)
    head = "".join(f"<th>{html.escape(str(column))}</th>" for column in frame.columns)
    rows = "".join(
        "<tr>" + "".join(f'<td class="{_cell_class(value)}">{html.escape(_cell(value))}</td>' for value in row) + "</tr>"
        for row in frame.itertuples(index=False)
    )
    table = f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"
    return f'<div class="card">{_heading(component)}<div class="table-wrap">{table}</div>{_explanation(surface, component)}</div>'


def _insight(surface: Surface, component: dict) -> str:
    background, accent, icon = TONES.get(component.get("tone", "info"), TONES["info"])
    title = f"<strong>{html.escape(component['title'])}</strong>" if component.get("title") else ""
    return (
        f'<div class="card insight" style="background:{background};border-left-color:{accent}">'
        f'<span class="icon" style="color:{accent}">{icon}</span><div>{title}{markdown_html(surface.text(component["text"]))}</div></div>'
    )


def _figure_card(surface: Surface, component: dict, figures: list) -> str:
    """One card; with several figures (a chart and its map view) they become tabs that share the card."""
    plots = [_plot_html(figure, plot_config(name)) for name, figure in figures]
    caption = surface.text(component.get("caption", ""))
    footer = (f"<p class=caption>{html.escape(caption)}</p>" if caption else "") + _explanation(surface, component)
    if len(plots) == 1:
        return f'<div class="card">{_heading(component)}{plots[0]}{footer}</div>'
    buttons = "".join(
        f'<button class="tab{" on" if index == 0 else ""}">{html.escape(name)}</button>' for index, (name, _) in enumerate(figures)
    )
    panes = "".join(f'<div class="pane{" on" if index == 0 else ""}">{plot}</div>' for index, plot in enumerate(plots))
    return (
        f'<div class="card tabbed"><div class="tabhead">{_heading(component)}<div class="tabs">{buttons}</div></div>{panes}{footer}</div>'
    )


def _explanation(surface: Surface, component: dict) -> str:
    """How a score is calculated: the formula, each term with its weight, and the formula worked through for one row."""
    explain = component.get("explain")
    if not explain:
        return ""
    parts = [
        f'<div class="formula">{html.escape(surface.text(explain["formula"]))}</div>' if explain.get("formula") else "",
        _terms_table(explain.get("terms", [])),
        f'<div class="worked"><b>Worked example.</b> {markdown_html(surface.text(explain["example"]))}</div>'
        if explain.get("example")
        else "",
        f'<p class="caption">{html.escape(surface.text(explain["notes"]))}</p>' if explain.get("notes") else "",
    ]
    return f'<details class="explain" open><summary>ⓘ {html.escape(explain["title"])}</summary>{"".join(parts)}</details>'


def _terms_table(terms: list[dict]) -> str:
    if not terms:
        return ""
    weighted = any(term["weight"] for term in terms)
    rows = "".join(f"<tr>{_term_cells(term, weighted)}</tr>" for term in terms)
    head = "<th>Term</th><th>What it measures</th>" + ("<th>Weight</th>" if weighted else "")
    return f"<table class=terms><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


def _term_cells(term: dict, weighted: bool) -> str:
    weight = f"<td class=num>{html.escape(term['weight'])}</td>" if weighted else ""
    return f"<td class=term>{html.escape(term['term'])}</td><td>{html.escape(term['meaning'])}</td>{weight}"


def _plot_html(figure, config: dict) -> str:
    return pio.to_html(figure, include_plotlyjs=False, full_html=False, config=config, default_width="100%")


def _heading(component: dict) -> str:
    return f"<h3>{html.escape(component['title'])}</h3>" if component.get("title") else ""


def _cell(value) -> str:
    if isinstance(value, float):
        return f"{value:,.2f}".rstrip("0").rstrip(".") if abs(value) < 100 else f"{value:,.0f}"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    return "" if value is None else str(value)


def _cell_class(value) -> str:
    return "num" if isinstance(value, (int, float)) and not isinstance(value, bool) else ""


_CSS = f"""
*{{box-sizing:border-box}} body{{margin:0;background:#f4f3f0;font-family:{FONT};color:{TEXT_PRIMARY}}}
.dash{{max-width:1240px;margin:0 auto;padding:32px 24px 40px}}
h1{{font-size:28px;line-height:1.2;margin:0 0 6px;letter-spacing:-.015em;max-width:900px}}
.subtitle{{color:{TEXT_SECONDARY};margin:0 0 22px;font-size:15px}}
.row{{display:flex;gap:16px;margin-bottom:16px;flex-wrap:wrap}}
.cell{{min-width:0;display:flex;flex-direction:column}} .cell>.card{{width:100%}} .cell>.card:not(.kpi){{flex:1}}
@media (max-width:820px){{.cell{{flex-basis:100%!important}}}}
.card{{min-width:0;overflow:hidden;background:{SURFACE};border:1px solid {GRID};border-radius:12px;padding:16px 18px}}
h3{{font-size:14px;font-weight:600;margin:0 0 8px;color:{TEXT_PRIMARY}}}
.kpi-label{{font-size:13px;color:{TEXT_SECONDARY}}} .kpi-value{{font-size:32px;font-weight:650;letter-spacing:-.02em;margin-top:4px}}
.kpi-caption,.caption{{font-size:12.5px;color:{TEXT_SECONDARY};margin-top:6px}}
.insight{{display:flex;gap:12px;border-left:4px solid;font-size:14.5px;line-height:1.5}} .insight p{{margin:4px 0 0}}
.icon{{font-weight:700;font-size:16px;line-height:1.4}} .prose{{font-size:14.5px;line-height:1.55}}
.table-wrap{{overflow:auto;max-height:420px}} table{{border-collapse:collapse;width:100%;font-size:13px}}
th{{text-align:left;color:{TEXT_SECONDARY};font-weight:600;border-bottom:1px solid {GRID};padding:6px 8px}}
th{{position:sticky;top:0;background:{SURFACE}}}
td{{border-bottom:1px solid #f0efeb;padding:6px 8px}} td.num{{text-align:right;font-variant-numeric:tabular-nums}}
footer{{color:{TEXT_SECONDARY};font-size:12px;margin-top:18px}}
.tabhead{{display:flex;justify-content:space-between;align-items:flex-start;gap:12px}}
.tabs{{display:flex;gap:2px;background:#efeeea;border-radius:8px;padding:2px;flex:none}}
.tab{{border:0;background:none;font:inherit;font-size:12.5px;color:{TEXT_SECONDARY};padding:4px 12px;border-radius:6px;cursor:pointer}}
.tab.on{{background:{SURFACE};color:{TEXT_PRIMARY};box-shadow:0 1px 2px rgba(0,0,0,.08)}}
.pane{{display:none}} .pane.on{{display:block}}
.ask{{font-size:12.5px;font-weight:600;letter-spacing:.02em;color:{TEXT_SECONDARY};margin:0 0 4px}}
h1.question{{font-size:30px;margin:0 0 14px}}
h2.answer{{font-size:20px;font-weight:600;line-height:1.3;margin:0 0 6px;padding-left:12px;border-left:3px solid #2a78d6;max-width:900px}}
.explain{{margin-top:12px;border-top:1px solid {GRID};padding-top:10px;font-size:13.5px}}
.explain summary{{cursor:pointer;font-weight:600;color:{TEXT_PRIMARY}}}
.formula{{margin:10px 0;padding:10px 12px;background:#f4f3f0;border-radius:8px;overflow-x:auto;
 font-family:ui-monospace,Menlo,monospace;font-size:13px}}
table.terms{{font-size:13px;margin:6px 0}} td.term{{font-family:ui-monospace,Menlo,monospace;white-space:nowrap}}
.worked{{margin:8px 0;line-height:1.55}} .worked p{{display:inline;margin:0}}
nav.jump{{position:sticky;top:0;z-index:5;background:#f4f3f0ee;backdrop-filter:blur(6px);border-bottom:1px solid {GRID}}}
nav.jump div{{max-width:1240px;margin:0 auto;padding:8px 24px;display:flex;gap:6px;overflow-x:auto}}
nav.jump a{{flex:none;max-width:280px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:12.5px;color:{TEXT_PRIMARY};
text-decoration:none;background:{SURFACE};border:1px solid {GRID};border-radius:999px;padding:4px 12px}}
header.dash{{padding-bottom:8px}} header.dash p{{color:{TEXT_SECONDARY};max-width:860px;line-height:1.55}}
main.dash+main.dash{{border-top:1px solid {GRID}}} main.dash[id]{{scroll-margin-top:52px}}
section.choice{{display:none}} section.choice.on{{display:block}} .group-intro{{padding-bottom:0}} .group-intro:empty{{display:none}}
.group-intro p{{color:{TEXT_SECONDARY};max-width:860px;line-height:1.55;margin:0}}
nav.picker div{{flex-wrap:wrap;gap:10px;align-items:center}}
.switch{{display:flex;gap:2px;background:#e8e7e2;border-radius:999px;padding:3px}}
.opt{{border:0;background:none;font:inherit;font-size:13px;color:{TEXT_SECONDARY};padding:5px 14px;border-radius:999px;cursor:pointer}}
.opt.on{{background:{SURFACE};color:{TEXT_PRIMARY};font-weight:600;box-shadow:0 1px 2px rgba(0,0,0,.1)}} .opt[hidden]{{display:none}}
"""
