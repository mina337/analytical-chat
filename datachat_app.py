"""Data chat – ask anything about the data layer; dashboards are generated on the fly as A2UI.
Run with `streamlit run datachat_app.py`."""

from __future__ import annotations

import datetime as dt
import hmac
import json
from pathlib import Path

import streamlit as st

from datachat import autodash
from datachat.a2ui import Surface, to_json
from datachat.agent import DataAgent
from datachat.basemap import basemap_from
from datachat.maps_api import provider_from
from datachat.query_memory import QueryMemory
from datachat.render_html import dashboard_html
from datachat.render_streamlit import render_dashboard
from datachat.settings import load_data_settings, load_maps_settings
from datachat.stories import recipe_from_trace
from datachat.tools import DataTools, tools_for
from siteagent.config import load_app_config, load_llm_config

STYLESHEET = Path(__file__).parent / "assets" / "datachat.css"
SESSION_DEFAULTS = dict(messages=[], dashboard=None, table=None, dashboards=[], story_candidate=None, story_note=None)
HISTORY_TURNS = 10
EXAMPLES = [
    "Build me a dashboard: where is Mexico City's economy concentrated, and where is it growing?",
    "Which 10 colonias have the most coffee shops per 1,000 residents?",
    "Compare the 16 alcaldías on residents, businesses and jobs in one dashboard",
    "How many pharmacies are there, and which chains run them?",
    "Story dashboard on households with internet and cars by alcaldía",
    "What changed in business registrations since 2020?",
    "Show me all coffee shops within a 10 min drive of Plaza Antara Polanco",
]


def main() -> None:
    st.set_page_config(page_title="Data chat · generative dashboards", page_icon="✳️", layout="wide")
    st.markdown(f"<style>{STYLESHEET.read_text()}</style>", unsafe_allow_html=True)
    if not passcode_accepted():
        return
    settings = load_data_settings()
    tools = load_tools(settings)
    maps_settings = load_maps_settings()
    for key, value in SESSION_DEFAULTS.items():
        st.session_state.setdefault(key, value)
    provider = render_sidebar(tools, settings)
    memory = QueryMemory(settings.query_memory_file)
    render_memory(memory)
    render_stories(tools)
    agent = DataAgent(tools, settings, provider=provider, memory=memory)
    render_header(tools, settings, provider)
    chat_column, canvas_column = st.columns([0.85, 1.4], gap="medium")
    with chat_column:
        render_chat(agent, tools, memory)
    with canvas_column:
        render_canvas(maps_settings, tools)


def passcode_accepted() -> bool:
    expected = load_app_config().passcode
    if not expected or st.session_state.get("unlocked"):
        return True
    entered = st.text_input("Passcode", type="password")
    if entered and hmac.compare_digest(entered, expected):
        st.session_state.unlocked = True
        st.rerun()
    if entered:
        st.error("That passcode isn't right.")
    return False


@st.cache_resource(show_spinner="Connecting to the data layer…")
def load_tools(settings) -> DataTools:
    return tools_for(settings, maps=provider_from(load_maps_settings()))


def render_sidebar(tools: DataTools, settings) -> str:
    with st.sidebar:
        st.markdown("### Data layer")
        st.caption(settings.name)
        for table in tools.catalog.tables.values():
            with st.expander(f"`{table.name}` · {table.rows:,} rows"):
                st.caption(table.description)
                st.markdown("\n".join(f"- `{column.name}` {column.description}" for column in table.columns))
        if tools.methods.methods:
            st.markdown("### Methods")
            for method in tools.methods.methods.values():
                st.caption(f"**{method.header.get('title', method.name)}** · {method.kind} · {method.when_to_use}")
        if st.button("✨ Overview story of the largest table", use_container_width=True):
            show_overview(tools)
        st.markdown("### Engine")
        configured = load_llm_config().provider
        options = ["offline"] if configured == "offline" else [configured, "offline"]
        provider = st.selectbox("Reasoning engine", options, help="offline = profile-driven story dashboards, no API key")
        if st.button("Clear conversation", use_container_width=True):
            for key, value in SESSION_DEFAULTS.items():
                st.session_state[key] = type(value)() if value is not None else None
            st.rerun()
    return provider


def render_header(tools: DataTools, settings, provider: str) -> None:
    rows = sum(table.rows for table in tools.catalog.tables.values())
    st.markdown(
        '<h1 class="dc-title">✳️ Data chat</h1><div class="dc-sub">Ask anything about your data. '
        "Answers come from live SQL; dashboards are generated on the fly as A2UI.</div>"
        f'<span class="pill ok">{provider} engine</span><span class="pill">{len(tools.catalog.tables)} tables</span>'
        f'<span class="pill">{rows:,} rows</span>'
        f'<span class="pill">{"maps: " + tools.maps.name if tools.maps else "maps: no API key"}</span>',
        unsafe_allow_html=True,
    )


def render_chat(agent: DataAgent, tools: DataTools, memory: QueryMemory) -> None:
    with st.container(height=720):
        if not st.session_state.messages:
            st.markdown("**Try:**")
            for index, example in enumerate(EXAMPLES):
                if st.button(example, key=f"example_{index}", use_container_width=True):
                    run_question(agent, example)
                    st.rerun()
        for index, message in enumerate(st.session_state.messages):
            render_message(message, index, memory)
    question = st.chat_input("Ask a question or ask for a dashboard…")
    if question:
        with st.spinner("Querying and composing…"):
            run_question(agent, question)
        st.rerun()


def render_message(message: dict, index: int, memory: QueryMemory) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("examples"):
            st.caption("Used remembered answers: " + "; ".join(f"“{example['question']}”" for example in message["examples"]))
        if message["role"] == "assistant" and message.get("trace"):
            render_confirm(message, index, memory)
        if message.get("trace"):
            with st.expander(f"🔧 {len(message['trace'])} step(s) · how this was answered"):
                for step in message["trace"]:
                    arguments = step["args"].get("sql") or json.dumps(step["args"], ensure_ascii=False)[:1500]
                    st.code(f"{step['tool']}: {arguments}", language="sql" if "sql" in step["args"] else "json")
                    st.json(step.get("result", {}), expanded=False)


def render_confirm(message: dict, index: int, memory: QueryMemory) -> None:
    """A person confirms an answer; its working SQL is then offered to the agent for similar questions."""
    if message.get("remembered"):
        st.caption("✓ Remembered as a confirmed answer")
        return
    if st.button("👍 Correct, remember how this was answered", key=f"remember_{index}"):
        entry = memory.remember(message["question"], message["trace"])
        message["remembered"] = entry.id if entry else None
        if entry is None:
            st.warning("This answer ran no successful SQL, so there is nothing to remember.")
        else:
            st.rerun()


def render_memory(memory: QueryMemory) -> None:
    with st.sidebar, st.expander(f"🧠 Remembered answers ({len(memory.entries)})"):
        if not memory.entries:
            st.caption("Press 👍 under a correct answer to remember how it was answered.")
        for entry in list(memory.entries.values()):
            left, right = st.columns([0.85, 0.15])
            left.caption(f"{entry.question} · {entry.confirmed}")
            if right.button("🗑", key=f"forget_{entry.id}", help="Forget this answer"):
                memory.forget(entry.id)
                st.rerun()


def render_stories(tools: DataTools) -> None:
    stories = tools.stories.list()
    with st.sidebar, st.expander(f"📚 Saved stories ({len(stories)})"):
        if not stories:
            st.caption("Save a dashboard as a story to reopen it later on fresh data.")
        for story in stories:
            refreshed = (story.last_refresh or {}).get("at", "never")[:16].replace("T", " ")
            st.caption(f"**{story.name}** · v{story.latest['version']} · refreshed {refreshed}")
            open_column, delete_column = st.columns([0.8, 0.2])
            if open_column.button("Open on today's data", key=f"open_{story.id}", use_container_width=True):
                result = tools.call("refresh_story", {"story_id": story.id})
                absorb(result)
                st.session_state.story_candidate = None
                st.session_state.story_note = _story_note(story.name, result.data)
                st.rerun()
            if delete_column.button("🗑", key=f"delete_{story.id}", help="Delete this story"):
                tools.stories.delete(story.id)
                st.rerun()


def _story_note(name: str, data: dict) -> str:
    if data.get("errors"):
        return f"⚠️ {name} refreshed with problems: " + "; ".join(data["errors"][:3])
    changes = ", ".join(f"{change['kpi']} {change['before']} → {change['after']}" for change in data.get("changes", []))
    return f"✓ {name} refreshed on today's data. " + (f"Changed: {changes}." if changes else "No KPI changed since the last refresh.")


def render_save_story(tools: DataTools, messages: list) -> None:
    candidate = st.session_state.story_candidate
    if not candidate:
        return
    with st.form("save_story", clear_on_submit=True):
        default = Surface(messages).text(Surface(messages).components.get("title", {}).get("text", ""))[:80]
        name = st.text_input("Save this dashboard as a story", value=default)
        if st.form_submit_button("💾 Save story") and name.strip():
            story = tools.stories.save(name.strip(), candidate["spec"], candidate["setup"], candidate["question"])
            st.session_state.story_candidate = None
            st.session_state.story_note = f"✓ Saved as story “{story.name}” (version {story.latest['version']})."
            st.rerun()


def render_canvas(maps_settings, tools: DataTools) -> None:
    dashboard_tab, protocol_tab, data_tab = st.tabs(["📊 Dashboard", "🧩 A2UI stream", "📋 Data"])
    messages = st.session_state.dashboard
    with dashboard_tab:
        if not messages:
            st.info("Ask for a dashboard, or press **Overview story** in the sidebar. It will be generated here.")
        else:
            if st.session_state.story_note:
                st.info(st.session_state.story_note)
            render_dashboard(messages, basemap=basemap_from(maps_settings))
            render_save_story(tools, messages)
            file_name = f"dashboard_{dt.datetime.now():%Y%m%d_%H%M}.html"
            page = dashboard_html(messages, basemap=basemap_from(maps_settings, shared=True))
            st.download_button("Download as a standalone HTML page", page, file_name=file_name, mime="text/html")
    with protocol_tab:
        if messages:
            st.caption("The exact A2UI v1.0 messages the agent streamed: createSurface → updateComponents → updateDataModel.")
            st.code(to_json(messages), language="json")
        else:
            st.caption("A2UI messages appear here.")
    with data_tab:
        if st.session_state.table is not None:
            st.dataframe(st.session_state.table, use_container_width=True, hide_index=True)
        else:
            st.caption("The latest query result appears here.")


def run_question(agent: DataAgent, question: str) -> None:
    messages = st.session_state.messages
    history = [{"role": m["role"], "content": m["content"]} for m in messages][-HISTORY_TURNS:]
    messages.append({"role": "user", "content": question})
    trace, answer, examples = [], "", []
    for event in agent.run(question, history=history):
        if event["type"] == "memory":
            examples = event["examples"]
        elif event["type"] == "tool_call":
            trace.append({"tool": event["name"], "args": event["args"]})
        elif event["type"] == "tool_result":
            absorb(event["result"])
            trace[-1]["result"] = event["result"].data
        else:
            answer = event["text"]
    messages.append({"role": "assistant", "content": answer or "_(no answer)_", "trace": trace, "question": question, "examples": examples})
    recipe = recipe_from_trace(trace)
    if recipe:
        st.session_state.story_candidate = dict(spec=recipe[0], setup=recipe[1], question=question)
        st.session_state.story_note = None


def show_overview(tools: DataTools) -> None:
    table = max(tools.catalog.tables.values(), key=lambda item: item.rows).name
    spec = autodash.story_spec(tools, table)
    absorb(tools.call("render_dashboard", spec))
    st.session_state.story_candidate = dict(spec=spec, setup=[], question=f"Overview story of {table}")
    st.session_state.story_note = None


def absorb(result) -> None:
    if result.dashboard:
        st.session_state.dashboard = result.dashboard
    if result.table is not None and len(result.table):
        st.session_state.table = result.table


main()
