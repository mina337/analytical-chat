"""Atlas – site-selection agent for Ciudad de México.   streamlit run app.py"""
from __future__ import annotations
import json, os, datetime as dt
import numpy as np, pandas as pd, streamlit as st, pydeck as pdk
import plotly.graph_objects as go
from siteagent.agent import Agent
from siteagent.tools import Toolbox
from siteagent.engine import FACTORS

st.set_page_config(page_title="Atlas · Site-selection agent", page_icon="📍", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 1.2rem; padding-bottom: 0;}
  h1.atlas {font-size: 1.55rem; margin: 0 0 .1rem 0; letter-spacing: -.01em}
  .sub {color:#5b6472; font-size:.92rem; margin-bottom:.6rem}
  .pill {display:inline-block; padding:.12rem .55rem; border-radius:999px; background:#eef2f7; color:#334; font-size:.78rem; margin-right:.35rem}
  .pill.ok {background:#e3f4ec; color:#0b6b46} .pill.warn {background:#fff3df; color:#8a5a00}
  div[data-testid="stChatMessage"] {padding:.55rem .7rem}
  .legend span {display:inline-block; margin-right:.9rem; font-size:.8rem; color:#445}
  .legend i {display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:.3rem; vertical-align:middle}
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading the city (462k businesses, 9.1M residents)…")
def load():
    return Toolbox()

tb = load()
ss = st.session_state
ss.setdefault("messages", []); ss.setdefault("layers", []); ss.setdefault("chart", None); ss.setdefault("table", None)
ss.setdefault("view", dict(lat=19.4326, lon=-99.1332, zoom=14)); ss.setdefault("last_rank", None)

# ------------------------------------------------------------------ sidebar: controls
with st.sidebar:
    st.markdown("### Settings")
    providers = ["offline"] + (["anthropic"] if os.getenv("ANTHROPIC_API_KEY") else []) + (["openai"] if os.getenv("OPENAI_API_KEY") else [])
    provider = st.selectbox("Reasoning engine", providers, index=len(providers) - 1,
                            help="offline = deterministic planner (no API key). Set ANTHROPIC_API_KEY or OPENAI_API_KEY for full LLM reasoning.")
    brands = list(tb.e.city_brand_counts().index)
    brand = st.selectbox("Brand lens", brands, index=brands.index("Starbucks") if "Starbucks" in brands else 0)
    area = st.text_input("Area", "06000", help="Postal code, colonia, alcaldía, landmark or 'lat,lon,radius_m'")
    st.markdown("**Factor weights**")
    weights = {f: st.slider(lab, 0, 50, w, key="w_" + f) for f, (lab, w) in FACTORS.items()}
    gate = st.slider(f"Gate: min distance from an existing {brand} (m)", 0, 1500, 300, 50)
    rerank = st.button("Rank sites with these settings", type="primary", use_container_width=True)
    st.caption("Data: INEGI DENUE 05/2026 · Censo 2020 by block · OSM (06000). Rent, measured footfall and sales are not measured.")

agent = Agent(tb, provider=provider)
prefs = dict(brand=brand, area=area, weights=weights, min_brand_m=gate)

# ------------------------------------------------------------------ map rendering
def color_scale(v, lo, hi):
    t = 0 if hi == lo else (v - lo) / (hi - lo)
    stops = [(253, 231, 37), (94, 201, 98), (33, 145, 140), (59, 82, 139), (68, 1, 84)]
    t = min(max(t, 0), 1) * (len(stops) - 1); i = int(min(t, len(stops) - 2)); f = t - i
    return [int(stops[i][k] + (stops[i + 1][k] - stops[i][k]) * f) for k in range(3)]

def deck_layers(layers):
    out = []
    for L in layers:
        t, data = L["type"], L.get("data", [])
        if not data: continue
        if t == "polygons":
            out.append(pdk.Layer("PolygonLayer", data, get_polygon="polygon", get_fill_color=L.get("color", [80, 120, 200, 25]),
                                 get_line_color=L.get("line", [80, 120, 200, 160]), line_width_min_pixels=1, stroked=True, pickable=False))
        elif t == "h3":
            df = pd.DataFrame(data); v = L.get("value", "score")
            ok = df[df.get("gate", "") == ""] if "gate" in df else df
            lo, hi = (ok[v].quantile(.05), ok[v].max()) if len(ok) else (0, 1)
            df["fill"] = [([150, 150, 150, 70] if (str(g) != "") else color_scale(s, lo, hi) + [170]) for s, g in zip(df[v], df.get("gate", [""] * len(df)))]
            df["tip"] = [f"{c.title()} · score {s:.1f}" + (f" · gated: {g}" if g else "") for c, s, g in zip(df.get("colonia", ""), df[v], df.get("gate", [""] * len(df)))]
            out.append(pdk.Layer("H3HexagonLayer", df, get_hexagon="hex", get_fill_color="fill", extruded=False, pickable=True, stroked=False, opacity=0.75))
        elif t == "heat":
            out.append(pdk.Layer("HeatmapLayer", data, get_position="[lon, lat]", get_weight=L.get("weight", "units"), radius_pixels=40, opacity=.55))
        elif t == "points":
            df = pd.DataFrame(data); df["tip"] = df.get("label", "")
            out.append(pdk.Layer("ScatterplotLayer", df, get_position="[lon, lat]", get_fill_color=L.get("color", [0, 112, 74, 230]),
                                 get_radius=L.get("radius", 25), radius_min_pixels=3, stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=1, pickable=True))
        elif t == "circle":
            out.append(pdk.Layer("ScatterplotLayer", data, get_position="[lon, lat]", get_radius=L.get("radius", 400), filled=True, get_fill_color=[30, 120, 220, 25],
                                 stroked=True, get_line_color=[30, 120, 220, 200], line_width_min_pixels=2))
        elif t == "picks":
            df = pd.DataFrame(data); df["tip"] = df.get("label", ""); df["txt"] = df["rank"].astype(str)
            out.append(pdk.Layer("ScatterplotLayer", df, get_position="[lon, lat]", get_fill_color=[17, 24, 39, 240], get_radius=34, radius_min_pixels=9,
                                 stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=2, pickable=True))
            out.append(pdk.Layer("TextLayer", df, get_position="[lon, lat]", get_text="txt", get_color=[255, 255, 255], get_size=13, get_alignment_baseline="'center'"))
    return out

def fit_view(layers):
    pts = []
    focus = [L for L in layers if L["type"] in ("picks", "polygons", "circle")] or layers
    for L in focus:
        for d in L.get("data", [])[:3000]:
            if "lat" in d: pts.append((d["lat"], d["lon"]))
            elif "polygon" in d: pts += [(p[1], p[0]) for p in d["polygon"]]
    if not pts: return ss.view
    a = np.array(pts); la, lo = a[:, 0], a[:, 1]
    span = max(la.max() - la.min(), (lo.max() - lo.min()) * .9, 0.004)
    zoom = float(np.clip(np.log2(360 / span) - 0.7, 9, 16.5))
    return dict(lat=float(np.median(la)), lon=float(np.median(lo)), zoom=zoom)

def absorb(result):
    if result.map: ss.layers = result.map; ss.view = fit_view(result.map)
    if result.chart: ss.chart = result.chart
    if result.table is not None and len(result.table): ss.table = result.table

def run_question(q):
    ss.messages.append({"role": "user", "content": q})
    trace, answer = [], ""
    history = [m for m in ss.messages[:-1] if m["role"] in ("user", "assistant")][-8:]
    for ev in agent.run(q, history=[{"role": m["role"], "content": m["content"]} for m in history], prefs=prefs):
        if ev["type"] == "tool_call": trace.append({"tool": ev["name"], "args": ev["args"]})
        elif ev["type"] == "tool_result":
            absorb(ev["result"]); trace[-1]["result"] = ev["result"].data
            if ev["name"] == "rank_sites" and "error" not in ev["result"].data: ss.last_rank = ev["result"].data
        else: answer = ev["text"]
    ss.messages.append({"role": "assistant", "content": answer, "trace": trace})

def report_html(d, chart):
    rows = "".join(f"<tr><td>{p['rank']}</td><td><b>{p['where']}</b><br><small>{p['colonia']} · {p['lat']}, {p['lon']}</small></td><td>{p['score']}</td><td>p{p['dna_fit_percentile']}</td>"
                   f"<td>{p['huff_captured'] - p['huff_cannibalised']:,}</td><td>{int(p['cannibalisation_ratio'] * 100)}%</td><td>{int(p['p_stays_top_k'] * 100)}% {p['robustness']}</td><td>{p['data_confidence']}</td>"
                   f"<td><small>{'; '.join(x['feature'] + ' ' + x['direction'] for x in p['drivers'])}</small></td></tr>" for p in d["picks"])
    fig = go.Figure(chart).to_html(include_plotlyjs="cdn", full_html=False) if chart else ""
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Site report – {d['brand']} – {d['area']}</title>
<style>body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:1050px;margin:32px auto;color:#1f2937;padding:0 16px}}table{{border-collapse:collapse;width:100%;font-size:14px}}
td,th{{border-bottom:1px solid #e5e7eb;padding:8px;text-align:left;vertical-align:top}}th{{background:#f8fafc}}.muted{{color:#6b7280}}</style></head><body>
<h1>{d['brand']} – site report, {d['area']}</h1><p class="muted">Generated {dt.date.today()} by Atlas. {d['candidates']} candidates; {d['gated_out']} gated ({d['gate']}). Weights: {json.dumps(d['weights_used'])}</p>
<table><tr><th>#</th><th>Where</th><th>Score</th><th>DNA fit</th><th>Net capture</th><th>Cannibal.</th><th>Stays top-k</th><th>Conf.</th><th>Local drivers</th></tr>{rows}</table>
{fig}<h3>Method</h3><p>Brand DNA learned from all of the brand's CDMX stores (leave-one-alcaldía-out validated). Huff gravity model with every competitor (λ=2, 1.2 km). Robustness = 400 Dirichlet draws around the weights.
Not measured: {', '.join(d['not_measured'])}.</p><p class="muted">Data: INEGI DENUE 05/2026, INEGI Censo 2020 (block level), OpenStreetMap contributors.</p></body></html>"""

# ------------------------------------------------------------------ layout
st.markdown('<h1 class="atlas">📍 Atlas — site-selection agent</h1><div class="sub">Ask about any area of Mexico City. Every number comes from a tool: learned brand DNA, Huff capture & cannibalisation, robustness checks.</div>', unsafe_allow_html=True)
st.markdown(f'<span class="pill ok">{provider} engine</span><span class="pill">{len(tb.e.biz):,} businesses</span><span class="pill">{int(tb.e.blocks.pobtot.sum()):,} residents</span><span class="pill">{len(brands)} brands</span>', unsafe_allow_html=True)

if rerank:
    with st.spinner("Scoring candidates, running Huff and 400 robustness draws…"):
        r = tb.call("rank_sites", dict(area=area, brand=brand, k=5, weights=weights, min_brand_m=gate))
        absorb(r)
        if "error" not in r.data:
            ss.last_rank = r.data
            ss.messages.append({"role": "assistant", "content": agent.planner.w_rank_sites(r.data), "trace": [{"tool": "rank_sites", "args": dict(area=area, brand=brand, weights=weights, min_brand_m=gate), "result": r.data}]})
        else:
            ss.messages.append({"role": "assistant", "content": "⚠️ " + r.data["error"]})

left, right = st.columns([1.2, 1], gap="medium")
with right:
    chat = st.container(height=700)
    with chat:
        if not ss.messages:
            st.markdown("**Try:**")
            examples = [f"Where should {brand} open its next 5 stores in {area}?", f"What drives {brand} locations?", f"Tell me about {area}",
                        f"Find white space for {brand} in Benito Juárez", f"What if a competitor opens at 19.4326,-99.1332 for {brand}?",
                        f"How many coffee shops are in {area}?", "Chart the business mix in Roma Norte"]
            for i, ex in enumerate(examples):
                if st.button(ex, key=f"ex{i}", use_container_width=True): run_question(ex); st.rerun()
        for m in ss.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("trace"):
                    with st.expander(f"🔧 {len(m['trace'])} tool call(s)"):
                        for t in m["trace"]:
                            st.code(f"{t['tool']}({json.dumps(t['args'], ensure_ascii=False)[:600]})", language="python")
                            st.json(t.get("result", {}), expanded=False)
    q = st.chat_input("Ask about an area, a brand, a corner…")
    if q:
        with st.spinner("Thinking with tools…"): run_question(q)
        st.rerun()

with left:
    v = ss.view
    deck = pdk.Deck(layers=deck_layers(ss.layers), initial_view_state=pdk.ViewState(latitude=v["lat"], longitude=v["lon"], zoom=v["zoom"], pitch=0),
                    map_provider="carto", map_style="light", tooltip={"text": "{tip}"})
    st.pydeck_chart(deck, height=520, use_container_width=True)
    st.markdown('<div class="legend"><span><i style="background:#111827"></i>Top picks</span><span><i style="background:#00704a"></i>Existing brand stores</span>'
                '<span><i style="background:#dc5a3c"></i>Competitors</span><span><i style="background:linear-gradient(90deg,#fde725,#21918c,#440154)"></i>Candidate score (low→high)</span>'
                '<span><i style="background:#999"></i>Gated</span></div>', unsafe_allow_html=True)
    t1, t2, t3 = st.tabs(["📊 Chart", "📋 Table", "📄 Report"])
    with t1:
        if ss.chart: st.plotly_chart(go.Figure(ss.chart), use_container_width=True)
        else: st.caption("Charts appear here when a tool produces one.")
    with t2:
        if ss.table is not None: st.dataframe(ss.table, use_container_width=True, hide_index=True)
        else: st.caption("Tables appear here.")
    with t3:
        if ss.last_rank:
            st.download_button("Download site report (HTML)", report_html(ss.last_rank, ss.chart), file_name=f"site_report_{ss.last_rank['brand']}_{dt.date.today()}.html", mime="text/html")
        else: st.caption("Rank sites to generate a shareable report.")
