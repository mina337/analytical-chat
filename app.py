"""Atlas – site-selection agent, one region at a time (Mexico City, Dallas–Fort Worth…). Run with `streamlit run app.py`.
Open a region directly with ?region=<key>, e.g. ?region=dfw."""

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
from siteagent.region import Region, available_regions, load_region
from siteagent.report import site_report_html
from siteagent.tools import Toolbox
from siteagent.usecases import UseCase, use_cases

STYLESHEET = Path(__file__).parent / "assets" / "app.css"
DEFAULT_ZOOM = 14
SESSION_DEFAULTS = dict(messages=[], layers=[], chart=None, table=None, last_rank=None)
HISTORY_TURNS = 8
RETAIL = "retail"
RETAIL_LABEL = "Retail store (brand lens)"
MAX_CRITERION_WEIGHT = 50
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
    region = choose_region()
    toolbox = load_toolbox(region.key)
    for key, value in SESSION_DEFAULTS.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("view", default_view(region))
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


def choose_region() -> Region:
    """Region from the sidebar, defaulting to ?region= in the link. Switching clears the chat and the map."""
    keys = available_regions()
    requested = st.query_params.get("region")
    names = {key: load_region(key).name for key in keys}
    preferred = requested if requested in keys else load_region().key
    key = st.sidebar.selectbox("Region", keys, index=keys.index(preferred) if preferred in keys else 0, format_func=names.get)
    if st.session_state.get("region") != key:
        for name in (*SESSION_DEFAULTS, "view"):
            st.session_state.pop(name, None)
        st.session_state.region = key
        st.query_params["region"] = key
    return load_region(key)


def default_view(region: Region) -> dict:
    return dict(lat=region.center[0], lon=region.center[1], zoom=DEFAULT_ZOOM)


@st.cache_resource(show_spinner="Loading the region's data…", max_entries=1)
def load_toolbox(region_key: str) -> Toolbox:
    """One region in memory at a time, so the free host can serve several regions."""
    return Toolbox(region=load_region(region_key))


def render_sidebar(toolbox: Toolbox) -> dict:
    with st.sidebar:
        st.markdown("### Settings")
        providers = available_providers()
        provider = st.selectbox("Reasoning engine", providers, index=len(providers) - 1, help=ENGINE_HELP)
        cases = use_cases(toolbox.region.key) if toolbox.engine.suitability else {}
        case_key = choose_use_case(cases)
        prefs = retail_controls(toolbox) if case_key == RETAIL else use_case_controls(toolbox, cases[case_key])
        rerank = st.button("Rank sites with these settings", type="primary", use_container_width=True)
        st.caption(f"Data: {toolbox.region.sources}. Not measured: {', '.join(not_measured(toolbox, cases.get(case_key)))}.")
    return dict(provider=provider, prefs=prefs, rerank=rerank)


def choose_use_case(cases: dict[str, UseCase]) -> str:
    """Which kind of site the client is choosing: a store for a brand, or a warehouse or data center on the site grid."""
    if not cases:
        return RETAIL
    labels = {RETAIL: RETAIL_LABEL, **{key: case.name for key, case in cases.items()}}
    return st.selectbox("Site-selection use case", list(labels), format_func=labels.get, key="use_case")


def retail_controls(toolbox: Toolbox) -> dict:
    region = toolbox.region
    brands = list(toolbox.engine.brand_store_counts().index)
    brand = st.selectbox("Brand lens", brands, index=brands.index("Starbucks") if "Starbucks" in brands else 0)
    area = st.text_input("Area", region.default_area, help=region.area_hint)
    st.markdown("**Factor weights**")
    weights = {factor: st.slider(label, 0, 50, default, key="w_" + factor) for factor, (label, default) in FACTORS.items()}
    gate_default, gate_step = int(region.meters(300)), int(region.meters(50))
    gate = st.slider(f"Gate: min distance from an existing {brand} (m)", 0, int(region.meters(1500)), gate_default, gate_step)
    return dict(brand=brand, area=area, weights=weights, min_brand_m=gate)


def use_case_controls(toolbox: Toolbox, case: UseCase) -> dict:
    """The use case's own criteria as weight sliders, and its hard gates, which the sliders never relax."""
    region = toolbox.region
    st.caption(case.summary)
    area = st.text_input("Area", region.short_name, help=region.area_hint, key=f"area_{case.key}")
    st.markdown("**Criterion weights**")
    weights = {
        criterion.key: st.slider(criterion.label, 0, MAX_CRITERION_WEIGHT, int(criterion.weight), key=f"w_{case.key}_{criterion.key}")
        for criterion in case.criteria
    }
    st.markdown("**Gates** (always applied)\n" + "\n".join(f"- {gate.label}" for gate in case.gates))
    return dict(use_case=case.key, area=area, use_case_weights=weights)


def not_measured(toolbox: Toolbox, case: UseCase | None) -> tuple[str, ...]:
    return case.not_measured if case else toolbox.region.not_measured


def render_header(toolbox: Toolbox, provider: str) -> None:
    engine = toolbox.engine
    st.markdown(
        f'<h1 class="atlas">📍 Atlas — site-selection agent</h1><div class="sub">Ask about any area of {toolbox.region.name}. '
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
    if prefs.get("use_case"):
        rank_use_case(toolbox, prefs)
        return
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


def rank_use_case(toolbox: Toolbox, prefs: dict) -> None:
    arguments = dict(use_case=prefs["use_case"], area=prefs["area"], k=5, weights=prefs["use_case_weights"])
    with st.spinner("Scoring the site grid and running 400 robustness draws…"):
        result = toolbox.call("rank_locations", dict(arguments))
    absorb(result)
    if "error" in result.data:
        st.session_state.messages.append({"role": "assistant", "content": "⚠️ " + result.data["error"]})
        return
    trace = [{"tool": "rank_locations", "args": arguments, "result": result.data}]
    st.session_state.messages.append({"role": "assistant", "content": answers.rank_locations(result.data), "trace": trace})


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
    examples = use_case_examples(agent, prefs) if prefs.get("use_case") else retail_examples(agent, prefs)
    st.markdown("**Try:**")
    for index, example in enumerate(examples):
        if st.button(example, key=f"example_{index}", use_container_width=True):
            run_question(agent, example, prefs)
            st.rerun()


def retail_examples(agent: Agent, prefs: dict) -> list[str]:
    brand, area, region = prefs["brand"], prefs["area"], agent.region
    lat, lon = region.example_point
    return [
        f"Where should {brand} open its next 5 stores in {area}?",
        f"What drives {brand} locations?",
        f"Tell me about {area}",
        f"Find white space for {brand} in {region.example_district}",
        f"What if a competitor opens at {lat},{lon} for {brand}?",
        f"How many coffee shops are in {area}?",
        f"Chart the business mix in {region.example_neighbourhood}",
    ]


def use_case_examples(agent: Agent, prefs: dict) -> list[str]:
    """The use case's demo questions for this region (usecases/<key>.toml), else questions built from templates."""
    region = agent.region
    case = use_cases(region.key)[prefs["use_case"]]
    if case.examples:
        return list(case.examples)
    name = case.name.lower()
    lat, lon = region.example_point
    return [
        f"Top 5 {name} sites in {prefs['area']}",
        f"Top 3 {name} sites in {region.example_district}",
        f"Explain {lat},{lon} for a {name}",
        f"What are the criteria for a {name}?",
        "How many substations of 138 kV or more are in " + region.example_district + "?",
    ]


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
        "Download site report (HTML)",
        site_report_html(ranking, st.session_state.chart, load_region(st.session_state.region)),
        file_name=file_name,
        mime="text/html",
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
