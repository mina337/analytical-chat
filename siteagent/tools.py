"""Agent tools: JSON-schema definitions + a dispatcher.

Every tool returns a ToolResult with:
  data   -> compact JSON the LLM reasons over (small, numbers rounded)
  map    -> layers for the map pane (points / h3 / polygons)
  table  -> optional DataFrame for the UI
  chart  -> optional plotly figure (as dict)
"""
from __future__ import annotations
import json, re
from dataclasses import dataclass, field
from typing import Any
import numpy as np, pandas as pd
import duckdb, h3
from .engine import Engine, FACTORS, FEATURES, meters, clean_name

@dataclass
class ToolResult:
    data: Any
    map: list = field(default_factory=list)
    table: pd.DataFrame | None = None
    chart: dict | None = None
    area: Any = None

def _r(x, n=2):
    if isinstance(x, dict): return {k: _r(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_r(v, n) for v in x]
    if isinstance(x, (float, np.floating)): return None if np.isnan(x) else round(float(x), n)
    if isinstance(x, (np.integer,)): return int(x)
    return x

BRAND_ENUM_NOTE = "Exact brand name as stored, e.g. Starbucks, Cielito Querido, Oxxo, 7-Eleven, Farmacias del Ahorro. Call list_brands if unsure."
AREA_NOTE = "Postal code (06000), colonia (Roma Norte, Polanco), alcaldía (Cuauhtémoc), 'CDMX', a landmark name, or 'lat,lon,radius_m'."

TOOL_SPECS = [
    dict(name="area_profile", description="Profile an area: businesses, density vs city, daytime workers, residents, schooling, car ownership, street vendors, new openings, transit, brands present, and what the area is *special* at (location quotients). Use first for 'tell me about X' or before recommending.",
         input_schema={"type": "object", "properties": {"area": {"type": "string", "description": AREA_NOTE}}, "required": ["area"]}),
    dict(name="rank_sites", description="Rank candidate sites in an area for a brand. Scores = weighted glass-box factors (brand DNA fit learned from all the brand's stores city-wide, Huff net demand capture after cannibalisation, footfall proxy, affluence, transit, anchors, low competition). Gates out sites too close to an existing brand store. Returns robustness (probability the site stays top-k when weights vary) and a data-confidence grade.",
         input_schema={"type": "object", "properties": {
             "area": {"type": "string", "description": AREA_NOTE}, "brand": {"type": "string", "description": BRAND_ENUM_NOTE},
             "k": {"type": "integer", "default": 5}, "min_brand_m": {"type": "number", "default": 300, "description": "Gate: minimum metres from an existing store of the brand."},
             "weights": {"type": "object", "description": "Optional factor weights (any scale): " + ", ".join(FACTORS), "additionalProperties": {"type": "number"}}},
             "required": ["area", "brand"]}),
    dict(name="find_whitespace", description="Find white space: places whose catchment looks like where the brand already succeeds (learned DNA) but with no brand store within min_brand_m.",
         input_schema={"type": "object", "properties": {"area": {"type": "string", "description": AREA_NOTE}, "brand": {"type": "string"}, "k": {"type": "integer", "default": 8}, "min_brand_m": {"type": "number", "default": 800}}, "required": ["area", "brand"]}),
    dict(name="brand_dna", description="Explain where a brand opens: learns from all its DENUE stores vs. the rest of the city, spatially cross-validated (leave-one-alcaldía-out AUC), with the strongest positive/negative drivers and medians around its stores vs elsewhere.",
         input_schema={"type": "object", "properties": {"brand": {"type": "string"}}, "required": ["brand"]}),
    dict(name="profile_site", description="Deep profile of one location (400 m walk catchment): workers, residents, rivals, anchors, transit, schooling; with brand: DNA fit percentile + local drivers, Huff capture and cannibalisation, nearest own store.",
         input_schema={"type": "object", "properties": {"lat": {"type": "number"}, "lon": {"type": "number"}, "brand": {"type": "string"}}, "required": ["lat", "lon"]}),
    dict(name="compare_sites", description="Compare 2-5 locations side by side for a brand, including catchment overlap between them (cannibalisation risk between candidates).",
         input_schema={"type": "object", "properties": {"points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}}, "brand": {"type": "string"}}, "required": ["points", "brand"]}),
    dict(name="simulate_opening", description="What-if: a competitor (who='competitor') or the brand itself (who='brand') opens at lat/lon. Returns the % demand change for each of the brand's stores within 1.5 km (Huff model).",
         input_schema={"type": "object", "properties": {"lat": {"type": "number"}, "lon": {"type": "number"}, "brand": {"type": "string"}, "who": {"type": "string", "enum": ["competitor", "brand"], "default": "competitor"}}, "required": ["lat", "lon", "brand"]}),
    dict(name="lookalikes", description="Find places in an area most similar to a reference site (default: the brand's best-fitting existing store city-wide).",
         input_schema={"type": "object", "properties": {"brand": {"type": "string"}, "area": {"type": "string"}, "ref_lat": {"type": "number"}, "ref_lon": {"type": "number"}, "k": {"type": "integer", "default": 6}}, "required": ["brand", "area"]}),
    dict(name="run_sql", description="Read-only DuckDB SQL for any count/aggregate question. Tables: businesses(id,name,code,activity,category,brand,coffee,transit,workers,street,colonia,alcaldia,cp,center_type,center_name,unit_type,year,lat,lon,h9,h10); micro(h10,h9,lat,lon,alcaldia,colonia,cp,units,workers,office_workers,coffee,pobtot,vivpar_hab,vph_autom,vph_inter,n_hotel,n_culture,...); blocks(mun,nom_mun,ageb,mza,lat,lon,pobtot,graproes,vph_autom,vivpar_hab). cp is 5-digit zero-padded. Use ILIKE for names. Max 200 rows returned.",
         input_schema={"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}),
    dict(name="make_chart", description="Plot a chart from a SQL query. kind: bar|line|scatter|pie|histogram.",
         input_schema={"type": "object", "properties": {"sql": {"type": "string"}, "kind": {"type": "string", "enum": ["bar", "line", "scatter", "pie", "histogram"]}, "x": {"type": "string"}, "y": {"type": "string"}, "color": {"type": "string"}, "title": {"type": "string"}}, "required": ["sql", "kind", "x"]}),
    dict(name="list_brands", description="List brands detectable in the data with their CDMX store counts.", input_schema={"type": "object", "properties": {}}),
]

class Toolbox:
    def __init__(self, engine: Engine | None = None):
        self.e = engine or Engine()
        self.db = duckdb.connect()
        d = self.e.store_dir
        for t in ("businesses", "micro", "blocks"):
            self.db.execute(f"create view {t} as select * from read_parquet('{(d / (t + '.parquet')).as_posix()}')")

    # ---------------------------------------------------------------- dispatcher
    def call(self, name: str, args: dict) -> ToolResult:
        fn = getattr(self, "t_" + name, None)
        if fn is None: return ToolResult({"error": f"unknown tool {name}"})
        try:
            if "brand" in args and args["brand"]: args["brand"] = self.canon_brand(args["brand"])
            return fn(**args)
        except Exception as ex:  # tools never crash the agent; the LLM sees the error and can recover
            return ToolResult({"error": f"{type(ex).__name__}: {ex}"})

    def canon_brand(self, b: str) -> str:
        nb = re.sub(r"[^a-z0-9]", "", b.lower())
        for x in self.e.brands:
            if re.sub(r"[^a-z0-9]", "", x.lower()) == nb: return x
        for x in self.e.brands:
            if nb in re.sub(r"[^a-z0-9]", "", x.lower()): return x
        return b

    # ---------------------------------------------------------------- map helpers
    def _area_layer(self, area):
        cells = sorted(set(area.micro.h9))
        polys = [[[lo, la] for la, lo in h3.cell_to_boundary(c)] for c in cells]
        return dict(type="polygons", name=f"Area: {area.name}", data=[{"polygon": p} for p in polys], color=[80, 120, 200, 25], line=[80, 120, 200, 160])

    def _brand_layer(self, brand, area=None, color=(0, 112, 74)):
        b = self.e.biz[self.e.biz.brand == brand]
        if area is not None:
            la, lo = area.micro.lat, area.micro.lon
            b = b[b.lat.between(la.min() - .01, la.max() + .01) & b.lon.between(lo.min() - .011, lo.max() + .011)]
        return dict(type="points", name=f"Existing {brand}", data=b[["lat", "lon", "name", "street"]].assign(label=b.name.map(clean_name)).to_dict("records"), color=[*color, 230], radius=28)

    def _comp_layer(self, brand, area):
        comp, _ = self.e.competitor_set(brand); comp = comp[~comp.own]
        la, lo = area.micro.lat, area.micro.lon
        c = comp[comp.lat.between(la.min() - .006, la.max() + .006) & comp.lon.between(lo.min() - .007, lo.max() + .007)]
        return dict(type="points", name="Competitors", data=c[["lat", "lon"]].assign(label=c.name.str.title()).to_dict("records"), color=[220, 90, 60, 150], radius=12)

    # ---------------------------------------------------------------- tools
    def t_list_brands(self):
        return ToolResult(self.e.city_brand_counts().to_dict())

    def t_area_profile(self, area):
        p = self.e.area_profile(area); a = self.e.resolve_area(area)
        heat = a.micro[["lat", "lon", "units"]].to_dict("records")
        return ToolResult(_r(p), map=[self._area_layer(a), dict(type="heat", name="Business density", data=heat, weight="units")], area=a)

    def t_rank_sites(self, area, brand, k=5, min_brand_m=300, weights=None):
        r = self.e.rank_sites(area, brand, k=int(k), weights=weights, min_brand_m=float(min_brand_m))
        P = r["picks"]; fac = list(FACTORS)
        picks = []
        for _, p in P.iterrows():
            picks.append(dict(rank=int(p["rank"]), where=p.corner, colonia=p.colonia.title(), lat=round(p.lat, 6), lon=round(p.lon, 6),
                              score=round(p.score, 1), points={FACTORS[f][0]: round(p["pts_" + f], 1) for f in fac},
                              dna_fit_percentile=int(p.fit_pct * 100), huff_captured=int(p.captured), huff_cannibalised=int(p.cannibalised),
                              cannibalisation_ratio=round(p.cannib_ratio, 2), p_stays_top_k=round(p.p_topk, 2), robustness=p.robustness,
                              data_confidence=p.confidence, nearest_own_m=int(p.dist_own_m), competitors_300m=int(p.competitors_300m),
                              drivers=p.drivers[:3]))
        data = dict(area=r["area"].name, brand=brand, weights_used=r["weights"], candidates=r["n_candidates"],
                    gated_out=r["n_gated"], gate=f"no site within {min_brand_m:.0f} m of an existing {brand}", picks=picks,
                    not_measured=["rent / real-estate cost", "measured footfall counts", "household income (schooling is the proxy)", "client sales"])
        C = r["candidates"]
        cand_layer = dict(type="h3", name="Candidate score", data=C.assign(hex=C.h10, label=C.corner if "corner" in C else C.colonia)[["hex", "score", "gate", "colonia"]].to_dict("records"), value="score")
        pick_layer = dict(type="picks", name="Top picks", data=[dict(lat=x["lat"], lon=x["lon"], rank=x["rank"], label=f"#{x['rank']} {x['where']} ({x['score']})") for x in picks])
        tab = pd.DataFrame([{**{k: v for k, v in x.items() if k not in ("points", "drivers")}, **x["points"]} for x in picks])
        chart = self._points_chart(picks)
        return ToolResult(data, map=[self._area_layer(r["area"]), cand_layer, self._comp_layer(brand, r["area"]), self._brand_layer(brand, r["area"]), pick_layer], table=tab, chart=chart, area=r["area"])

    def _points_chart(self, picks):
        import plotly.graph_objects as go
        fig = go.Figure()
        pal = ["#1f4e79", "#2e86ab", "#57b8a5", "#a5d6a7", "#f2c14e", "#f08a4b", "#c8553d"]
        for (f, (lab, _)), col in zip(FACTORS.items(), pal):
            fig.add_bar(name=lab, marker_color=col, y=[f"#{p['rank']} {p['where'][:28]}" for p in picks], x=[p["points"][lab] for p in picks], orientation="h")
        fig.update_layout(barmode="stack", title="Why each pick scores (points per factor)", height=320, yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-0.25), margin=dict(l=10, r=10, t=40, b=10))
        return fig.to_dict()

    def t_find_whitespace(self, area, brand, k=8, min_brand_m=800):
        r = self.e.find_whitespace(area, brand, int(k), float(min_brand_m)); S = r["sites"]
        sites = [dict(where=s.corner, colonia=s.colonia.title(), alcaldia=s.alcaldia, lat=round(s.lat, 6), lon=round(s.lon, 6),
                      dna_fit_percentile=int(s.fit_pct * 100), nearest_own_m=int(s.dist_own_m), whitespace=round(s.whitespace, 2)) for _, s in S.iterrows()]
        lay = dict(type="picks", name="White space", data=[dict(lat=s["lat"], lon=s["lon"], rank=i + 1, label=f"{s['where']} (fit p{s['dna_fit_percentile']}, {s['nearest_own_m']} m from nearest)") for i, s in enumerate(sites)])
        return ToolResult(dict(area=r["area"].name, brand=brand, rule=f"DNA fit high, no {brand} within {min_brand_m:.0f} m", sites=sites),
                          map=[self._area_layer(r["area"]), self._brand_layer(brand, r["area"]), lay], table=pd.DataFrame(sites), area=r["area"])

    def t_brand_dna(self, brand):
        bm = self.e.brand_model(brand)
        co = bm["coefs"].sort_values()
        ct = bm["contrast"].copy(); ct.index = [FEATURES[i] for i in ct.index]
        data = dict(brand=brand, stores=bm["n_stores"], cells_with_store=bm["pos_cells"], cells_compared=bm["n_cells"], model=bm["kind"],
                    spatial_cv_auc=round(bm["auc_spatial_cv"], 3), share_of_stores_in_top10pct_cells=round(bm["capture_top10"], 2),
                    strongest_positive=[FEATURES[i] for i in co.index[::-1][:5]], strongest_negative=[FEATURES[i] for i in co.index[:4]],
                    medians_store_vs_other=_r(ct.round(2).to_dict("index")))
        import plotly.graph_objects as go
        cc = co[(co.abs() > 0.05)]
        fig = go.Figure(go.Bar(x=cc.values, y=[FEATURES[i] for i in cc.index], orientation="h", marker_color=["#c0504d" if v < 0 else "#1f7a5a" for v in cc.values]))
        fig.update_layout(title=f"{brand} location DNA (standardised drivers)", height=420, margin=dict(l=10, r=10, t=40, b=10))
        return ToolResult(data, map=[self._brand_layer(brand)], chart=fig.to_dict(), table=ct.reset_index().rename(columns={"index": "feature"}))

    def t_profile_site(self, lat, lon, brand=None):
        p = self.e.profile_site(float(lat), float(lon), brand)
        lay = [dict(type="circle", name="400 m catchment", data=[dict(lat=lat, lon=lon)], radius=400), dict(type="picks", name="Site", data=[dict(lat=lat, lon=lon, rank=1, label=p["corner"])])]
        if brand: lay.append(self._brand_layer(brand))
        return ToolResult(_r(p), map=lay)

    def t_compare_sites(self, points, brand):
        pts = [(float(a), float(b)) for a, b in points]
        r = self.e.compare_sites(pts, brand)
        lay = [dict(type="circle", name="Catchments", data=[dict(lat=a, lon=b) for a, b in pts], radius=400),
               dict(type="picks", name="Sites", data=[dict(lat=a, lon=b, rank=i + 1, label=f"Site {i + 1}") for i, (a, b) in enumerate(pts)]), self._brand_layer(brand)]
        keep = ["corner", "businesses", "daytime_workers", "residents", "coffee_shops", "avg_schooling", "fit_percentile", "huff_captured", "huff_cannibalised", "cannibalisation_ratio", "nearest_own_m", "confidence"]
        tab = pd.DataFrame([{k: s.get(k) for k in keep} for s in r["sites"]], index=[f"Site {i + 1}" for i in range(len(pts))]).T
        return ToolResult(_r(dict(sites=[{k: s.get(k) for k in keep + ['drivers']} for s in r["sites"]], overlaps=r["overlaps"])), map=lay, table=tab.reset_index())

    def t_simulate_opening(self, lat, lon, brand, who="competitor"):
        r = self.e.simulate_opening(float(lat), float(lon), brand, who)
        lay = [dict(type="picks", name="New opening", data=[dict(lat=lat, lon=lon, rank=0, label=f"New {who}")]),
               dict(type="points", name="Affected stores", data=[dict(lat=x["lat"], lon=x["lon"], label=f"{x['store']}: {x['change_pct']}%") for x in r["impact"]], color=[200, 60, 60, 220], radius=30)]
        return ToolResult(_r(dict(who=who, brand=brand, total_change_pct=r.get("total_change_pct"), impact=[{k: v for k, v in x.items() if k not in ("lat", "lon")} for x in r["impact"][:10]], note=r.get("note"))), map=lay, table=pd.DataFrame(r["impact"]))

    def t_lookalikes(self, brand, area, ref_lat=None, ref_lon=None, k=6):
        r = self.e.lookalikes(brand, area, ref_lat, ref_lon, int(k)); S = r["sites"]
        sites = [dict(where=s.corner, colonia=s.colonia.title(), lat=round(s.lat, 6), lon=round(s.lon, 6), similarity=round(s.similarity, 2)) for _, s in S.iterrows()]
        lay = [dict(type="picks", name="Lookalikes", data=[dict(lat=s["lat"], lon=s["lon"], rank=i + 1, label=f"{s['where']} (sim {s['similarity']})") for i, s in enumerate(sites)]),
               dict(type="points", name="Reference", data=[dict(lat=r["ref_lat"], lon=r["ref_lon"], label=r["reference"])], color=[250, 180, 0, 255], radius=45)]
        return ToolResult(dict(reference=r["reference"], sites=sites), map=lay, table=pd.DataFrame(sites))

    def t_run_sql(self, sql):
        s = sql.strip().rstrip(";")
        if not re.match(r"(?is)^\s*(with|select)\b", s) or re.search(r"(?i)\b(insert|update|delete|drop|create|alter|copy|attach|install|load|pragma|export)\b", s):
            return ToolResult({"error": "Only read-only SELECT/WITH queries are allowed."})
        df = self.db.execute(s).df()
        lay = []
        if {"lat", "lon"} <= set(df.columns) and len(df):
            lay = [dict(type="points", name="Query result", data=df[["lat", "lon"]].assign(label=df.iloc[:, 0].astype(str)).head(5000).to_dict("records"), color=[120, 60, 200, 200], radius=18)]
        return ToolResult(dict(rows=len(df), columns=list(df.columns), result=_r(df.head(200).to_dict("records"))), map=lay, table=df.head(500))

    def t_make_chart(self, sql, kind, x, y=None, color=None, title=None):
        import plotly.express as px
        r = self.t_run_sql(sql)
        if "error" in r.data: return r
        df = r.table
        f = {"bar": px.bar, "line": px.line, "scatter": px.scatter, "pie": px.pie, "histogram": px.histogram}[kind]
        if kind == "pie": fig = f(df, names=x, values=y, title=title)
        elif kind == "histogram": fig = f(df, x=x, color=color, title=title)
        else: fig = f(df, x=x, y=y, color=color, title=title)
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10))
        return ToolResult(dict(plotted=True, rows=len(df), preview=_r(df.head(15).to_dict("records"))), chart=fig.to_dict(), table=df)
