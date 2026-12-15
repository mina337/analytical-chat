"""Renders A2UI dashboard messages inside Streamlit."""

from __future__ import annotations

import html

import streamlit as st

from .a2ui import Surface
from .basemap import DEFAULT_BASEMAP, Basemap
from .figures import component_figures, plot_config
from .markdown_lite import to_html as markdown_html
from .theme import TONES


def render_dashboard(messages: list[dict], key: str = "dash", basemap: Basemap = DEFAULT_BASEMAP) -> None:
    surface = Surface(messages)
    for index, child in enumerate(surface.children(surface.root)):
        _render(surface, child, f"{key}_{index}", basemap)


def _render(surface: Surface, component: dict, key: str, basemap: Basemap) -> None:
    kind = component["component"]
    if kind == "Row":
        children = surface.children(component)
        columns = st.columns([child.get("weight", 1) for child in children], gap="small")
        for index, (column, child) in enumerate(zip(columns, children)):
            with column:
                _render(surface, child, f"{key}_{index}", basemap)
        return
    if kind in ("Chart", "Map"):
        _figures(surface, component, component_figures(surface, component, basemap), key)
        return
    renderer = {"Text": _text, "Kpi": _kpi, "DataTable": _table, "Insight": _insight}.get(kind)
    if renderer:
        renderer(surface, component, key)


def _text(surface: Surface, component: dict, key: str) -> None:
    text = surface.text(component["text"])
    variant = component.get("variant", "body")
    if variant == "question":
        st.markdown(f'<p class="dash-ask">Question</p><h1 class="dash-title">{html.escape(text)}</h1>', unsafe_allow_html=True)
    elif variant == "h1":
        st.markdown(f'<h1 class="dash-title">{html.escape(text)}</h1>', unsafe_allow_html=True)
    elif variant == "h2":
        st.markdown(f'<h2 class="dash-answer">{html.escape(text)}</h2>', unsafe_allow_html=True)
    elif variant == "caption":
        st.markdown(f'<p class="dash-subtitle">{html.escape(text)}</p>', unsafe_allow_html=True)
    else:
        with st.container(border=True):
            _title(component)
            st.markdown(text)


def _kpi(surface: Surface, component: dict, key: str) -> None:
    caption = surface.text(component.get("caption", ""))
    st.markdown(
        f'<div class="dash-card kpi"><div class="kpi-label">{html.escape(component["label"])}</div>'
        f'<div class="kpi-value">{html.escape(surface.kpi_text(component))}</div>'
        f"{f'<div class=kpi-caption>{html.escape(caption)}</div>' if caption else ''}</div>",
        unsafe_allow_html=True,
    )
    _explanation(surface, component)


def _table(surface: Surface, component: dict, key: str) -> None:
    with st.container(border=True):
        _title(component)
        st.dataframe(surface.frame(component), hide_index=True, use_container_width=True, height=280)
        _explanation(surface, component)


def _insight(surface: Surface, component: dict, key: str) -> None:
    background, accent, icon = TONES.get(component.get("tone", "info"), TONES["info"])
    title = f"<strong>{html.escape(component['title'])}</strong>" if component.get("title") else ""
    st.markdown(
        f'<div class="dash-insight" style="background:{background};border-left-color:{accent}">'
        f'<span style="color:{accent};font-weight:700">{icon}</span>'
        f"<div>{title}{markdown_html(surface.text(component['text']))}</div></div>",
        unsafe_allow_html=True,
    )


def _figures(surface: Surface, component: dict, figures: list, key: str) -> None:
    """One bordered card; a chart with a map view shows Chart and Map tabs. Maps pan and zoom with the mouse."""
    with st.container(border=True):
        _title(component)
        if len(figures) == 1:
            name, figure = figures[0]
            st.plotly_chart(figure, use_container_width=True, config=plot_config(name), key=key)
        else:
            for index, (tab, (name, figure)) in enumerate(zip(st.tabs([name for name, _ in figures]), figures)):
                with tab:
                    st.plotly_chart(figure, use_container_width=True, config=plot_config(name), key=f"{key}_{index}")
        caption = surface.text(component.get("caption", ""))
        if caption:
            st.caption(caption)
        _explanation(surface, component)


def _explanation(surface: Surface, component: dict) -> None:
    """How a score is calculated: formula, terms with weights, and the formula worked through for one row."""
    explain = component.get("explain")
    if not explain:
        return
    with st.expander(f"ⓘ {explain['title']}", expanded=True):
        if explain.get("formula"):
            st.code(surface.text(explain["formula"]), language=None)
        if explain.get("terms"):
            rows = [{"Term": term["term"], "What it measures": term["meaning"], "Weight": term["weight"]} for term in explain["terms"]]
            st.dataframe(rows, hide_index=True, use_container_width=True)
        if explain.get("example"):
            st.markdown(f"**Worked example.** {surface.text(explain['example'])}")
        if explain.get("notes"):
            st.caption(surface.text(explain["notes"]))


def _title(component: dict) -> None:
    if component.get("title"):
        st.markdown(f"**{component['title']}**")
