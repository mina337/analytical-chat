"""Atlas – site-selection agent for Ciudad de México. Run with `streamlit run app.py`."""

from __future__ import annotations

import datetime as dt
import hmac
import json
from pathlib import Path

import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from siteagent import answers
from siteagent.agent import Agent
from siteagent.config import load_app_config, load_llm_config
from siteagent.deck import fit_view, to_deck_layers
from siteagent.ranking import FACTORS
from siteagent.report import site_report_html
from siteagent.tools import Toolbox

STYLESHEET = Path(__file__).parent / "assets" / "app.css"
DEFAULT_VIEW = dict(lat=19.4326, lon=-99.1332, zoom=14)
SESSION_DEFAULTS = dict(messages=[], layers=[], chart=None, table=None, view=DEFAULT_VIEW, last_rank=None)
HISTORY_TURNS = 8
ENGINE_HELP = "offline = deterministic planner (no API key). Add your provider and key to config.toml for full LLM reasoning."
LEGEND = [
    ("#111827", "Top picks"),
    ("#00704a", "Existing brand stores"),
    ("#dc5a3c", "Competitors"),
    ("linear-gradient(90deg,#fde725,#21918c,#440154)", "Candidate score (low→high)"),
    ("#999", "Gated"),
]


def main() -> None:
    st.set_page_config(page_title="Atlas · Site-selection agent", page_icon="📍", layout="wide")
    st.markdown(f"<style>{STYLESHEET.read_text()}</style>", unsafe_allow_html=True)
    if not passcode_accepted():
        return
    toolbox = load_toolbox()
    for key, value in SESSION_DEFAULTS.items():
        st.session_state.setdefault(key, value)
    settings = render_sidebar(toolbox)
    agent = Agent(toolbox, provider=settings["provider"])
    render_header(toolbox, settings["provider"])
    if settings["rerank"]:
        rerank_from_controls(toolbox, settings["prefs"])
    map_column, chat_column = st.columns([1.2, 1], gap="medium")
    with chat_column:
        render_chat(agent, settings["prefs"])
    with map_column:
        render_map_panel()


def passcode_accepted() -> bool:
    expected = load_app_config().passcode
    if not expected or st.session_state.get("unlocked"):
        return True
    st.markdown('<h1 class="atlas">📍 Atlas — site-selection agent</h1>', unsafe_allow_html=True)
    entered = st.text_input("Passcode", type="password", placeholder="Enter the passcode you were sent")
    if entered and hmac.compare_digest(entered, expected):
        st.session_state.unlocked = True
        st.rerun()
    if entered:
        st.error("That passcode isn't right.")
    return False


@st.cache_resource(show_spinner="Loading the city (462k businesses, 9.1M residents)…")
def load_toolbox() -> Toolbox:
    return Toolbox()


def render_sidebar(toolbox: Toolbox) -> dict:
    with st.sidebar:
        st.markdown("### Settings")
        providers = available_providers()
        provider = st.selectbox("Reasoning engine", providers, index=len(providers) - 1, help=ENGINE_HELP)
        brands = list(toolbox.engine.brand_store_counts().index)
        brand = st.selectbox("Brand lens", brands, index=brands.index("Starbucks") if "Starbucks" in brands else 0)
        area = st.text_input("Area", "06000", help="Postal code, colonia, alcaldía, landmark or 'lat,lon,radius_m'")
        st.markdown("**Factor weights**")
        weights = {factor: st.slider(label, 0, 50, default, key="w_" + factor) for factor, (label, default) in FACTORS.items()}
        gate = st.slider(f"Gate: min distance from an existing {brand} (m)", 0, 1500, 300, 50)
        rerank = st.button("Rank sites with these settings", type="primary", use_container_width=True)
        st.caption("Data: INEGI DENUE 05/2026 · Censo 2020 by block · OSM (06000). Rent, measured footfall and sales are not measured.")
    prefs = dict(brand=brand, area=area, weights=weights, min_brand_m=gate)
    return dict(provider=provider, prefs=prefs, rerank=rerank, brands=brands)


def render_header(toolbox: Toolbox, provider: str) -> None:
    engine = toolbox.engine
    st.markdown(
        '<h1 class="atlas">📍 Atlas — site-selection agent</h1><div class="sub">Ask about any area of Mexico City. '
        "Every number comes from a tool: learned brand DNA, Huff capture & cannibalisation, robustness checks.</div>",
        unsafe_allow_html=True,
    )
    pills = [
        f'<span class="pill ok">{provider} engine</span>',
        f'<span class="pill">{len(engine.businesses):,} businesses</span>',
        f'<span class="pill">{int(engine.blocks.pobtot.sum()):,} residents</span>',
        f'<span class="pill">{len(engine.brands)} brands</span>',
    ]
    st.markdown("".join(pills), unsafe_allow_html=True)


def rerank_from_controls(toolbox: Toolbox, prefs: dict) -> None:
    arguments = dict(area=prefs["area"], brand=prefs["brand"], k=5, weights=prefs["weights"], min_brand_m=prefs["min_brand_m"])
    with st.spinner("Scoring candidates, running Huff and 400 robustness draws…"):
        result = toolbox.call("rank_sites", dict(arguments))
    absorb(result)
    if "error" in result.data:
        st.session_state.messages.append({"role": "assistant", "content": "⚠️ " + result.data["error"]})
        return
    st.session_state.last_rank = result.data
    trace = [{"tool": "rank_sites", "args": arguments, "result": result.data}]
    st.session_state.messages.append({"role": "assistant", "content": answers.rank_sites(result.data), "trace": trace})


def render_chat(agent: Agent, prefs: dict) -> None:
    with st.container(height=700):
        if not st.session_state.messages:
            render_examples(agent, prefs)
        for message in st.session_state.messages:
            render_message(message)
    question = st.chat_input("Ask about an area, a brand, a corner…")
    if question:
        with st.spinner("Thinking with tools…"):
            run_question(agent, question, prefs)
        st.rerun()


def render_examples(agent: Agent, prefs: dict) -> None:
    brand, area = prefs["brand"], prefs["area"]
    examples = [
        f"Where should {brand} open its next 5 stores in {area}?",
        f"What drives {brand} locations?",
        f"Tell me about {area}",
        f"Find white space for {brand} in Benito Juárez",
        f"What if a competitor opens at 19.4326,-99.1332 for {brand}?",
        f"How many coffee shops are in {area}?",
        "Chart the business mix in Roma Norte",
    ]
    st.markdown("**Try:**")
    for index, example in enumerate(examples):
        if st.button(example, key=f"example_{index}", use_container_width=True):
            run_question(agent, example, prefs)
            st.rerun()


def render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("trace"):
            with st.expander(f"🔧 {len(message['trace'])} tool call(s)"):
                for step in message["trace"]:
                    st.code(f"{step['tool']}({json.dumps(step['args'], ensure_ascii=False)[:600]})", language="python")
                    st.json(step.get("result", {}), expanded=False)


def render_map_panel() -> None:
    view = st.session_state.view
    deck = pdk.Deck(
        layers=to_deck_layers(st.session_state.layers),
        initial_view_state=pdk.ViewState(latitude=view["lat"], longitude=view["lon"], zoom=view["zoom"], pitch=0),
        map_provider="carto",
        map_style="light",
        tooltip={"text": "{tip}"},
    )
    st.pydeck_chart(deck, height=520, use_container_width=True)
    legend = "".join(f'<span><i style="background:{color}"></i>{label}</span>' for color, label in LEGEND)
    st.markdown(f'<div class="legend">{legend}</div>', unsafe_allow_html=True)
    chart_tab, table_tab, report_tab = st.tabs(["📊 Chart", "📋 Table", "📄 Report"])
    with chart_tab:
        render_chart()
    with table_tab:
        render_table()
    with report_tab:
        render_report()


def render_chart() -> None:
    if st.session_state.chart:
        st.plotly_chart(go.Figure(st.session_state.chart), use_container_width=True)
    else:
        st.caption("Charts appear here when a tool produces one.")


def render_table() -> None:
    if st.session_state.table is not None:
        st.dataframe(st.session_state.table, use_container_width=True, hide_index=True)
    else:
        st.caption("Tables appear here.")


def render_report() -> None:
    ranking = st.session_state.last_rank
    if not ranking:
        st.caption("Rank sites to generate a shareable report.")
        return
    file_name = f"site_report_{ranking['brand']}_{dt.date.today()}.html"
    st.download_button(
        "Download site report (HTML)", site_report_html(ranking, st.session_state.chart), file_name=file_name, mime="text/html"
    )


def run_question(agent: Agent, question: str, prefs: dict) -> None:
    messages = st.session_state.messages
    history = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] in ("user", "assistant")][-HISTORY_TURNS:]
    messages.append({"role": "user", "content": question})
    trace, answer = [], ""
    for event in agent.run(question, history=history, prefs=prefs):
        if event["type"] == "tool_call":
            trace.append({"tool": event["name"], "args": event["args"]})
        elif event["type"] == "tool_result":
            record_tool_result(event, trace)
        else:
            answer = event["text"]
    messages.append({"role": "assistant", "content": answer, "trace": trace})


def record_tool_result(event: dict, trace: list) -> None:
    result = event["result"]
    absorb(result)
    trace[-1]["result"] = result.data
    if event["name"] == "rank_sites" and "error" not in result.data:
        st.session_state.last_rank = result.data


def absorb(result) -> None:
    if result.map:
        st.session_state.layers = result.map
        st.session_state.view = fit_view(result.map, st.session_state.view)
    if result.chart:
        st.session_state.chart = result.chart
    if result.table is not None and len(result.table):
        st.session_state.table = result.table


def available_providers() -> list[str]:
    configured = load_llm_config().provider
    return ["offline"] if configured == "offline" else ["offline", configured]


main()
