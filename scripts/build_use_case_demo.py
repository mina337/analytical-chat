"""Builds docs/demo/use_cases.html: several site-selection use cases answered from one region's data (a coffee brand,
a last-mile delivery station, a regional distribution center, a data center), for every region with a site grid, in the
same dashboard format as the map examples page (scripts/build_map_views.py). Two switches at the top choose the region
(Mexico City | Dallas–Fort Worth) and the use case; #<region>/<use case> in the link opens that view.

    python scripts/build_use_case_demo.py [--regions cdmx dfw] [--brand Starbucks]

Atlas's tools rank the sites; their results are written as tables to data/demo/<region>/ next to the region's store, and
each dashboard reads them with SQL. Every number on the page therefore comes from the same tools the chat agent calls.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import os
import re
import shutil

import h3
import pandas as pd

from datachat.basemap import basemap_from
from datachat.render_html import Choice, switcher_html
from datachat.settings import DataSettings, load_maps_settings
from datachat.tools import DataTools, tools_for
from siteagent.ranking import DEFAULT_MIN_BRAND_M
from siteagent.region import Region, available_regions, load_region
from siteagent.tools import Toolbox
from siteagent.usecases import Criterion, UseCase, use_case

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "docs" / "demo"
DEMO_DATA_DIR = PROJECT_ROOT / "data" / "demo"
STORE_TABLES = ("businesses", "sites", "infrastructure")
GRID_CASES = ("warehouse_lastmile", "warehouse_regional", "datacenter")
RETAIL_KEY = "retail"
OVERVIEW_KEY = "overview"
OUTPUT_FILE = "use_cases.html"
TAB_LABELS = {
    OVERVIEW_KEY: "All four side by side",
    RETAIL_KEY: "Coffee shop",
    "warehouse_lastmile": "Last-mile station",
    "warehouse_regional": "Distribution center",
    "datacenter": "Data center",
}
GROUP_LABELS = {"cdmx": "Mexico City"}
PICKS = 10
OVERVIEW_PICKS = 5
TOP_CELLS = 200
MAP_CELLS = 4000
SITE_RESOLUTION = 8
RETAIL_MAP_RESOLUTION = 9
MAX_OVERLAY_POINTS = 1500
SHORT_NAMES = {
    RETAIL_KEY: "coffee_shop",
    "warehouse_lastmile": "last_mile",
    "warehouse_regional": "regional_dc",
    "datacenter": "data_center",
}
QUESTIONS = {
    RETAIL_KEY: "Where should {brand} open its next stores in {area}?",
    "warehouse_lastmile": "Where should we put last-mile delivery stations in {area}?",
    "warehouse_regional": "Where should a regional distribution center go in {area}?",
    "datacenter": "Where should we build a data center in {area}?",
}
OVERVIEW_QUESTION = (
    "One region, one dataset: where would a coffee chain, a delivery operator, a distribution-center developer "
    "and a data-center developer each build in {area}?"
)
FEATURE_COLUMNS = {
    "households_20min": "households_20min",
    "km_to_interchange": "km_to_freeway_exit",
    "km_to_intermodal": "km_to_rail_terminal",
    "km_to_substation": "km_to_substation",
    "km_to_transmission": "km_to_power_line",
    "km_to_exchange": "km_to_internet_exchange",
    "data_centers_15km": "data_centers_15km",
    "industrial_share": "industrial_land_share",
    "logistics_workers_30min": "logistics_workers_30min",
    "warehouse_jobs_5km": "warehouse_jobs_5km",
    "residents_per_km2": "residents_per_km2",
    "flood_frequency": "flood_frequency",
    "storm_frequency": "storm_frequency",
    "ground_zone": "ground_zone",
    "subsidence_cm_per_year": "subsidence_cm_per_year",
    "market_fit": "pattern_fit",
}
LANDMARK_LABELS = {
    "interchange": "Freeway exit",
    "intermodal": "Rail terminal",
    "airport": "Commercial airport",
    "substation": "Substation ≥138 kV",
    "data_center": "Data center",
    "exchange": "Internet exchange",
}
HIGH_VOLTAGE_KV = 138
GATE_NAMES = {
    "residents_per_km2": "too dense",
    "flood_share": "in the flood zone",
    "flood_frequency": "chronic street flooding",
    "km_to_interchange": "far from a freeway exit",
    "km_to_substation": "far from a substation",
    "ground_zone": "on the soft lakebed",
    "open_space_share": "park, reserve or campus",
}
GATE_PHRASES = {
    "residents_per_km2": "too dense: {value:,.0f} residents/km² (max {max:,.0f})",
    "flood_share": "in the flood zone: {value:.0%} of the hexagon (max {max:.0%})",
    "flood_frequency": "street flooding: {value:.1f} incidents a year within 1 km (max {max:g})",
    "km_to_interchange": "far from a freeway exit: {value:.1f} km (max {max:g})",
    "km_to_substation": "far from a substation: {value:.1f} km (max {max:g})",
    "ground_zone": "on the soft lakebed (geotechnical zone {value:.0f})",
    "open_space_share": "{value:.0%} park, reserve or campus (max {max:.0%})",
}
# What differs between regions in the page's words: the pattern, the blind spots, a rival brand, a place to ask about.
REGION_COPY = {
    "cdmx": dict(
        pattern="Coffee follows offices, shoppers and income; last-mile stations follow households and freeway exits; distribution "
        "centers follow the northern rail yards (Vallejo, Pantaco) and the freight cluster around them; data centers follow "
        "high-voltage substations, the existing cluster in Santa Fe and firm hillside ground away from the old lakebed. One grid, "
        "scored four ways.",
        caveat="Land price, rents, land-use zoning (uso de suelo), parcel size, real drive times in Mexico City traffic, CFE grid "
        "capacity and water. Each use case lists its own gaps. Treat every list as a shortlist for a site visit, not a decision.",
        rival="Cielito Querido",
        place="Roma Norte",
        affluence_source="Censo 2020",
        retail_caveat="Rent and real-estate cost, measured footfall, store sales and drive times (straight-line distances are "
        "used). Treat the list as a shortlist for a site visit, not a decision.",
    ),
    "dfw": dict(
        pattern="Coffee follows offices, shoppers and income; last-mile stations follow households and freeway exits; distribution "
        "centers follow interstates, rail terminals and open land; data centers follow high-voltage substations and the existing "
        "data-center cluster. One grid, scored four ways.",
        caveat="Land price, rents, zoning, parcel size, real drive times, grid capacity and incentives. Each use case lists its own "
        "gaps below. Treat every list as a shortlist for a site visit, not a decision.",
        rival="Dutch Bros",
        place="Plano",
        affluence_source="ACS",
        retail_caveat="Rent and real-estate cost, measured footfall and traffic, store sales, and drive times (straight-line "
        "distances are used). Treat the list as a shortlist for a site visit, not a decision.",
    ),
}
INTRO = """<h1>One dataset per city, four site-selection decisions</h1>
<p>Choose a city and a use case above. Each view starts from the question a user asked; the dashboard below it is the
agent's answer. The same city data serves a coffee chain, a last-mile delivery operator, a distribution-center developer and
a data-center developer: only the criteria, weights and hard rules change. “All four side by side” compares them. Every map
pans, zooms with the scroll wheel and shows a popup on hover; every score comes with its formula worked through.</p>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regions", nargs="+", help="region keys (default: every region with a site grid)")
    parser.add_argument("--brand", default="Starbucks")
    arguments = parser.parse_args()
    keys = arguments.regions or [key for key in available_regions() if (load_region(key).store_dir / "sites.parquet").exists()]
    groups = [region_choice(load_region(key), arguments.brand) for key in keys]
    page = switcher_html("Site-selection use cases", INTRO, groups, basemap=basemap_from(load_maps_settings(), shared=True))
    output = OUTPUT_DIR / OUTPUT_FILE
    output.write_text(page)
    print(f"wrote {output} ({output.stat().st_size / 1e6:.1f} MB)")


def region_choice(region: Region, brand: str) -> Choice:
    """One region's five dashboards, from tables of its tool results written next to its store."""
    toolbox = Toolbox(region=region)
    if toolbox.engine.suitability is None:
        sys.exit(f"{region.name} has no site grid; build it with `python -m siteagent.build --region {region.key} --sites-only`")
    data_dir = DEMO_DATA_DIR / region.key
    export_tables(toolbox, region, brand, data_dir)
    tools = tools_for(DataSettings(data_dir=data_dir, semantic_file=data_dir / "semantic.toml"))
    specs = {OVERVIEW_KEY: overview_spec(region, brand), RETAIL_KEY: retail_spec(region, brand)}
    specs |= {key: grid_spec(region, use_case(key, region.key)) for key in GRID_CASES}
    tabs = tuple((SHORT_NAMES.get(key, key), TAB_LABELS[key], render(tools, spec)) for key, spec in specs.items())
    print(f"rendered {region.name}")
    return Choice(region.key, GROUP_LABELS.get(region.key, region.name.split(",")[0]), tabs=tabs)


def export_tables(toolbox: Toolbox, region: Region, brand: str, data_dir: Path) -> None:
    """The tool results the dashboards read: scored sites, picks and verdicts per use case, next to the region's store."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for table in STORE_TABLES:
        link = data_dir / f"{table}.parquet"
        link.unlink(missing_ok=True)
        _link_or_copy(region.store_dir / f"{table}.parquet", link)
    picks = {RETAIL_KEY: export_retail(toolbox, region, brand, data_dir)}
    for key in GRID_CASES:
        picks[key] = export_grid_case(toolbox, region, key, data_dir)
    _write(data_dir, "all_picks", all_picks(picks, region))
    _write(data_dir, "verdicts", verdicts(toolbox, brand, picks))


def export_retail(toolbox: Toolbox, region: Region, brand: str, data_dir: Path) -> pd.DataFrame:
    result = _checked(toolbox.call("rank_sites", dict(brand=brand, area=region.short_name, k=PICKS)))
    cells = next(layer for layer in result.map if layer["type"] == "h3")["data"]
    centres = [h3.cell_to_latlng(cell["hex"]) for cell in cells]
    scored = pd.DataFrame(
        dict(
            lat=[lat for lat, _ in centres],
            lon=[lon for _, lon in centres],
            score=[cell["score"] for cell in cells],
            city=[cell["neighbourhood"] for cell in cells],
            passes_rule=[not cell["gate"] for cell in cells],
        )
    )
    _write(data_dir, "scored_retail", scored)
    labels = list(result.data["picks"][0]["points"])
    picks = pd.DataFrame([_retail_pick(pick) for pick in result.data["picks"]])
    _write(data_dir, "picks_retail", picks)
    _write(data_dir, "points_retail", _points_long(picks, labels))
    model = _checked(toolbox.call("brand_dna", dict(brand=brand))).data
    _write(
        data_dir,
        "model_retail",
        pd.DataFrame(
            [dict(auc=model["spatial_cv_auc"], stores=model["stores"], share_in_top10=model["share_of_stores_in_top10pct_cells"])]
        ),
    )
    return picks


def export_grid_case(toolbox: Toolbox, region: Region, key: str, data_dir: Path) -> pd.DataFrame:
    case = use_case(key, region.key)
    ranking = toolbox.engine.suitability.rank(key, region.short_name, PICKS, None)
    answer = _checked(toolbox.call("rank_locations", dict(use_case=key, area=region.short_name, k=PICKS))).data
    scored = ranking["candidates"].rename(columns={**FEATURE_COLUMNS, **_area_columns(region)})
    keep = ["h8", "lat", "lon", "place", "district", "postal_code", "score", "passes_gates", *_value_columns(case)]
    keep += list(FEATURE_COLUMNS.values())
    _write(data_dir, f"scored_{key}", scored[[column for column in keep if column in scored.columns]])
    picks = ranking["picks"].rename(columns=FEATURE_COLUMNS).reset_index(drop=True)
    picks["site"] = [f"#{pick['rank']} {pick['where']}" for pick in answer["picks"]]
    picks["score"] = picks.score.round(1)
    picks["nearest"] = ["; ".join(_landmark_text(item) for item in pick["nearest"]) for pick in answer["picks"]]
    picks["p_stays_top"] = picks.pop("p_topk")
    picks = picks.drop(columns=[column for column in picks.columns if column.startswith("gate_")])
    _write(data_dir, f"picks_{key}", picks)
    _write(data_dir, f"points_{key}", _points_long(picks.rename(columns=_points_labels(case)), [c.label for c in case.criteria]))
    if case.pattern:
        model = toolbox.engine.suitability.patterns.model(case.pattern)
        summary = dict(auc=model["auc_spatial_cv"], capture_top10=model["capture_top10"], positive_cells=model["positive_cells"])
        _write(data_dir, f"model_{key}", pd.DataFrame([summary]))
    short_names = {gate.label: GATE_NAMES[gate.feature] for gate in case.gates}
    gates = [dict(rule=short_names.get(rule, rule), hexagons=count) for rule, count in answer["gates"].items()]
    _write(data_dir, f"gates_{key}", pd.DataFrame(gates))
    return picks


def all_picks(picks: dict[str, pd.DataFrame], region: Region) -> pd.DataFrame:
    frames = []
    for key, frame in picks.items():
        top = frame[frame["rank"] <= OVERVIEW_PICKS]
        frames.append(
            pd.DataFrame(
                dict(
                    case_order=len(frames),
                    use_case=_case_name(key, region),
                    rank=top["rank"],
                    lat=top.lat,
                    lon=top.lon,
                    score=top.score.round(1),
                    label=_case_name(key, region) + " " + top.site,
                )
            )
        )
    return pd.concat(frames, ignore_index=True)


def verdicts(toolbox: Toolbox, brand: str, picks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The #1 site of every use case, judged by every use case: one location, four different answers."""
    leaders = [(key, frame.iloc[0]) for key, frame in picks.items()]
    retail = _checked(toolbox.call("compare_sites", dict(brand=brand, points=[[pick.lat, pick.lon] for _, pick in leaders]))).data["sites"]
    min_brand_m = toolbox.region.meters(DEFAULT_MIN_BRAND_M)
    rows = []
    for (key, pick), retail_view in zip(leaders, retail, strict=False):
        row = dict(site=pick.site.split(" ", 1)[1], chosen_for=_case_name(key, toolbox.region))
        row[SHORT_NAMES[RETAIL_KEY]] = _retail_verdict(retail_view, brand, min_brand_m)
        for grid_key in GRID_CASES:
            row[SHORT_NAMES[grid_key]] = _grid_verdict(toolbox, pick, grid_key)
        rows.append(row)
    return pd.DataFrame(rows)


def overview_spec(region: Region, brand: str) -> dict:
    columns = ", ".join(SHORT_NAMES.values())
    copy, district = REGION_COPY[region.key], region.areas.district_label
    return dict(
        question=OVERVIEW_QUESTION.format(area=region.short_name),
        title="Same data, four answers: each business lands somewhere different, and each one's #1 site breaks another's hard rules",
        subtitle=f"{region.name} · {region.sources}",
        rows=[
            [
                _kpi(
                    "businesses",
                    "Businesses mapped",
                    "compact",
                    "select count(*) from businesses",
                    "one row per business, with brand and category",
                ),
                _kpi(
                    "hexagons",
                    "Hexagons scored",
                    "compact",
                    "select count(*) from sites",
                    "about 0.8 km² each, every one with every measure",
                ),
                _kpi(
                    "cases", "Use cases", "integer", "select count(distinct use_case) from all_picks", "one set of criteria and rules each"
                ),
                _kpi(
                    "shortlist",
                    "Sites shortlisted",
                    "integer",
                    "select count(*) from all_picks",
                    f"the top {OVERVIEW_PICKS} of each use case, spaced apart",
                ),
            ],
            [
                dict(
                    id="map",
                    type="map",
                    width=2,
                    title=f"The top {OVERVIEW_PICKS} sites of each use case",
                    color="use_case",
                    label="label",
                    sql="select lat, lon, use_case, label, score from all_picks",
                ),
                dict(
                    id="by_district",
                    type="chart",
                    kind="hbar",
                    title=f"Where each use case's shortlist lands ({district})",
                    x="district",
                    y="sites",
                    color="use_case",
                    sql=_district_of_picks_sql(region),
                ),
            ],
            [
                dict(
                    id="verdicts",
                    type="table",
                    width=2,
                    title="Same site, different verdict: each #1 site judged by every use case",
                    caption="Grid use cases: share of the region's hexagons the site beats. Coffee shop: brand-fit percentile.",
                    sql=f"select site, chosen_for, {columns} from verdicts",
                ),
                dict(
                    id="lead",
                    type="insight",
                    tone="positive",
                    title="Read across a row",
                    text="The #1 coffee-shop corner (**${/data/verdicts/0/site}**) gets: last-mile *${/data/verdicts/0/last_mile}*, "
                    "regional DC *${/data/verdicts/0/regional_dc}*, data center *${/data/verdicts/0/data_center}*. The #1 data-center "
                    "site (**${/data/verdicts/3/site}**) as a coffee shop: *${/data/verdicts/3/coffee_shop}*.",
                ),
            ],
            [
                dict(
                    id="pattern",
                    type="insight",
                    tone="info",
                    title="The pattern",
                    text=copy["pattern"],
                ),
                dict(
                    id="caveat",
                    type="insight",
                    tone="warning",
                    title="What the data can't see",
                    text=copy["caveat"],
                ),
                dict(
                    id="next",
                    type="insight",
                    tone="info",
                    title="Ask next",
                    text=f"“Compare ${{/data/verdicts/0/site}} and ${{/data/verdicts/3/site}} for a data center”, “What does it take to "
                    f"site a data center?”, or “Where should {brand} open in {copy['place']}?”",
                ),
            ],
        ],
    )


def retail_spec(region: Region, brand: str) -> dict:
    min_brand_m = f"{region.meters(DEFAULT_MIN_BRAND_M):,.0f}"
    copy, areas = REGION_COPY[region.key], region.areas
    return dict(
        question=QUESTIONS[RETAIL_KEY].format(brand=brand, area=region.short_name),
        title="${/data/top/0/site|text} leads; ${/kpi/open|integer} of the best ${/kpi/cands|integer} candidate cells keep "
        f"{min_brand_m} m from an existing {brand}",
        subtitle=f"Cells with businesses, scored on brand fit, demand captured from rivals (Huff), footfall, affluence, access and "
        f"anchors · {region.sources}",
        rows=[
            [
                _kpi(
                    "cands",
                    "Candidate cells ranked",
                    "integer",
                    "select count(*) from scored_retail",
                    "the best-scoring cells across the region",
                ),
                _kpi(
                    "open",
                    f"Clear of {brand}",
                    "integer",
                    "select count(*) from scored_retail where passes_rule",
                    f"no {brand} within {min_brand_m} m (avoids cannibalising its stores)",
                ),
                _kpi(
                    "auc",
                    "Brand DNA back-test",
                    "number",
                    "select round(auc, 2) from model_retail",
                    f"AUC on held-out {_plural(areas.district_label)}: 0.5 is a coin flip, 1 is perfect",
                ),
                _kpi("stores", f"{brand} stores today", "integer", "select stores from model_retail", "the stores the model learned from"),
            ],
            [
                dict(
                    id="top",
                    type="chart",
                    kind="hbar",
                    width=2,
                    title=f"Top {PICKS} {brand} sites (score 0–100)",
                    x="site",
                    y="score",
                    caption="Picks are spaced apart so they are not all in one cluster.",
                    sql="select * from picks_retail order by rank",
                    explain=_retail_explain(brand, copy["affluence_source"]),
                ),
                dict(
                    id="pick",
                    type="insight",
                    tone="positive",
                    title="Lead candidate",
                    text="**${/data/top/0/site}** scores ${/data/top/0/score|number}: it looks more like a " + brand + " location than "
                    "${/data/top/0/dna_fit_percentile|integer}% of candidates, captures ${/data/top/0/huff_captured|compact} people of "
                    "demand and the nearest " + brand + " is ${/data/top/0/nearest_own_m|integer} m away. It stays in the top "
                    f"{PICKS} in ${{/data/top/0/p_stays_top|percent}} of 400 weight variations.",
                ),
            ],
            [
                dict(
                    id="factors",
                    type="table",
                    width=2,
                    title="Why they rank: demand, cannibalisation and competition at each pick",
                    sql="select site, score, dna_fit_percentile, huff_captured, cannibalisation_ratio, nearest_own_m, competitors_nearby, "
                    "robustness from picks_retail order by rank",
                ),
                dict(
                    id="now",
                    type="chart",
                    kind="hbar",
                    title=f"Where {brand} is today (top {_plural(areas.neighbourhood_label)})",
                    x="place",
                    y="stores",
                    sql=f"select {areas.neighbourhood} as place, count(*) as stores from businesses where brand = '{brand}' "
                    "group by 1 order by stores desc limit 8",
                ),
            ],
            [
                dict(
                    id="map",
                    type="map",
                    kind="hex",
                    width=2,
                    resolution=RETAIL_MAP_RESOLUTION,
                    value="score",
                    agg="max",
                    color="layer",
                    title=f"Candidate score (best per cell, clear of {brand}); {brand} today and the top picks on top",
                    sql="select lat, lon, score from scored_retail where passes_rule",
                    overlay_sql=f"select lat, lon, '{brand} today' as layer, name as label from businesses where brand = '{brand}' "
                    "union all select lat, lon, 'Top picks' as layer, site as label from picks_retail",
                ),
                dict(
                    id="by_city",
                    type="chart",
                    kind="hbar",
                    title=f"Where the cells clear of {brand} are ({areas.neighbourhood_label})",
                    x="city",
                    y="cells",
                    sql="select city, count(*) as cells from scored_retail where passes_rule group by 1 order by cells desc limit 8",
                ),
            ],
            [
                dict(
                    id="points",
                    type="chart",
                    kind="hbar",
                    width=2,
                    title="Points per criterion, top 5",
                    x="site",
                    y="points",
                    color="criterion",
                    sql="select site, criterion, points from points_retail where rank <= 5 order by rank, criterion_order",
                ),
                dict(
                    id="pattern",
                    type="insight",
                    tone="info",
                    title="The pattern",
                    text=f"{brand} already clusters in ${{/data/now/0/place}} (${{/data/now/0/stores|integer}} stores). "
                    "The best open cells "
                    "sit in the office and retail corridors next to existing stores but far enough away not to eat their sales.",
                ),
            ],
            [
                dict(
                    id="caveat",
                    type="insight",
                    tone="warning",
                    title="What the data can't see",
                    text=copy["retail_caveat"],
                ),
                dict(
                    id="next",
                    type="insight",
                    tone="info",
                    title="Ask next",
                    text=f"“Compare ${{/data/top/0/site}} and ${{/data/top/1/site}}”, “What if a {copy['rival']} opens next to "
                    "${/data/top/0/site}?”, or “Re-rank with affluence weighted higher”.",
                ),
            ],
        ],
    )


def grid_spec(region: Region, case: UseCase) -> dict:
    key, district = case.key, region.areas.district_label
    return dict(
        question=QUESTIONS[key].format(area=region.short_name),
        title="${/data/top/0/site|text} leads; ${/kpi/open|compact} of ${/kpi/cands|compact} hexagons pass every hard rule for a "
        + case.short_name,
        subtitle=f"{case.summary} · {region.sources}",
        rows=[
            [
                _kpi("cands", "Hexagons scored", "compact", f"select count(*) from scored_{key}", "about 0.8 km² each, the whole region"),
                _kpi(
                    "open",
                    "Pass every hard rule",
                    "compact",
                    f"select count(*) from scored_{key} where passes_gates",
                    "; ".join(gate.label for gate in case.gates),
                ),
                *_pattern_kpis(region, case),
            ],
            [
                dict(
                    id="top",
                    type="chart",
                    kind="hbar",
                    width=2,
                    title=f"Top {PICKS} {case.short_name} sites (score 0–100)",
                    x="site",
                    y="score",
                    caption=f"Picks are at least {case.spacing_km:g} km apart so they are not all in one cluster.",
                    sql=f"select * from picks_{key} order by rank",
                    explain=_grid_explain(case),
                ),
                dict(
                    id="pick",
                    type="insight",
                    tone="positive",
                    title="Lead candidate",
                    text="**${/data/top/0/site}** scores ${/data/top/0/score|number}. Nearby: ${/data/top/0/nearest}. It stays in the top "
                    f"{PICKS} in ${{/data/top/0/p_stays_top|percent}} of 400 random weight variations "
                    "(${/data/top/0/robustness}).",
                ),
            ],
            [
                dict(
                    id="factors",
                    type="table",
                    width=2,
                    title="Why they rank: the measures behind each pick",
                    sql=f"select site, round(score, 1) as score, {_fact_columns(case)}, robustness from picks_{key} order by rank",
                ),
                dict(
                    id="gates",
                    type="chart",
                    kind="hbar",
                    title="Hexagons failing each hard rule",
                    x="rule",
                    y="hexagons",
                    sql=f"select rule, hexagons from gates_{key} order by hexagons desc",
                ),
            ],
            [
                dict(
                    id="map",
                    type="map",
                    kind="hex",
                    width=2,
                    resolution=SITE_RESOLUTION,
                    value="score",
                    agg="max",
                    color="layer",
                    title=f"Score of the best {MAP_CELLS:,} hexagons that pass every rule; infrastructure and the top picks on top",
                    sql=f"select lat, lon, score from scored_{key} where passes_gates order by score desc limit {MAP_CELLS}",
                    overlay_sql=_overlay_sql(key, case.landmarks),
                ),
                dict(
                    id="by_district",
                    type="chart",
                    kind="hbar",
                    title=f"Where the top {TOP_CELLS} hexagons are ({district})",
                    x="district",
                    y="hexagons",
                    sql=f"select district, count(*) as hexagons from (select * from scored_{key} where passes_gates order by score desc "
                    f"limit {TOP_CELLS}) group by 1 order by hexagons desc",
                ),
            ],
            [
                dict(
                    id="points",
                    type="chart",
                    kind="hbar",
                    width=2,
                    title="Points per criterion, top 5",
                    x="site",
                    y="points",
                    color="criterion",
                    sql=f"select site, criterion, points from points_{key} where rank <= 5 order by rank, criterion_order",
                ),
                dict(
                    id="pattern",
                    type="insight",
                    tone="info",
                    title="The pattern",
                    text="${/data/by_district/0/district} holds ${/data/by_district/0/hexagons|integer} of the top "
                    + str(TOP_CELLS)
                    + " hexagons. The strongest pull is “"
                    + _heaviest(case).label.lower()
                    + f"” ({_heaviest(case).weight:g}% of the "
                    "score); the hard rules remove ${/data/gates/0/hexagons|compact} hexagons for “${/data/gates/0/rule}” alone.",
                ),
            ],
            [
                dict(
                    id="caveat",
                    type="insight",
                    tone="warning",
                    title="What the data can't see",
                    text=_sentence(case.not_measured) + ". Treat the list as a shortlist for a site visit, not a decision.",
                ),
                dict(
                    id="next",
                    type="insight",
                    tone="info",
                    title="Ask next",
                    text="“Explain ${/data/top/0/site}”, “Compare ${/data/top/0/site} and ${/data/top/1/site}”, or “Re-rank with "
                    + _heaviest(case).label.lower()
                    + " weighted lower”.",
                ),
            ],
        ],
    )


def render(tools: DataTools, spec: dict) -> list[dict]:
    result = tools.call("render_dashboard", spec)
    if result.data.get("errors"):
        raise SystemExit(f"{spec['question'][:60]}: {result.data['errors']}")
    return result.dashboard


def _retail_explain(brand: str, affluence_source: str) -> dict:
    return dict(
        formula="score = Σ weight × factor, each factor scaled 0–1 among the candidates",
        terms=[
            dict(term="brand fit", meaning=f"how much the cell looks like where {brand} already is (learned Brand DNA)", weight="25"),
            dict(term="demand captured", meaning="people of demand won from rivals, net of own stores (Huff gravity model)", weight="25"),
            dict(term="footfall", meaning="workers, residents and visitors nearby", weight="15"),
            dict(term="affluence", meaning=f"schooling, car ownership and internet access ({affluence_source})", weight="10"),
            dict(term="transit", meaning="rail and bus stations nearby", weight="10"),
            dict(term="anchors", meaning="hotels, culture, universities and malls nearby", weight="10"),
            dict(term="low competition", meaning="few direct competitors nearby", weight="5"),
        ],
        example="**${/data/top/0/site}** scores **${/data/top/0/score}** = ${/data/top/0/pts_brand_dna_fit_learned} (brand fit) + "
        "${/data/top/0/pts_net_demand_captured_huff} (demand) + ${/data/top/0/pts_footfall_proxy_workers_residents_visitors} "
        "(footfall) + ${/data/top/0/pts_affluence_schooling_cars_internet} (affluence) + ${/data/top/0/pts_transit_access} "
        "(transit) + ${/data/top/0/pts_anchors_hotels_culture_universities_malls} (anchors) + "
        "${/data/top/0/pts_low_direct_competition} (low competition) points.",
        notes="Scale 0–100 and relative: it ranks the candidates against each other; it is not a sales forecast.",
    )


def _grid_explain(case: UseCase) -> dict:
    formula = " + ".join(f"{criterion.weight:g} × {_symbol(criterion)}" for criterion in case.criteria)
    example = " + ".join(f"{criterion.weight:g} × ${{/data/top/0/value_{criterion.key}|number}}" for criterion in case.criteria)
    return dict(
        formula=f"score = {formula}",
        terms=[
            dict(term="P(x)", meaning="percentile of x among all the region's hexagons: 0 = lowest, 1 = highest", weight=""),
            dict(term="e^(−km/s)", meaning="1 on top of the feature, falling with straight-line distance; s sets how fast", weight=""),
            *[dict(term=_symbol(criterion), meaning=criterion.label, weight=f"{criterion.weight:g}%") for criterion in case.criteria],
        ],
        example=f"**${{/data/top/0/site}}** scores **${{/data/top/0/score|number}}** = {example}.",
        notes="Scale 0–100 and comparable across the region. Values are shown rounded to 2 decimals.",
    )


def _symbol(criterion: Criterion) -> str:
    name = FEATURE_COLUMNS.get(criterion.feature, criterion.feature).replace("_", " ")
    if criterion.direction == "near":
        return f"e^(−{name}/{criterion.scale_km:g})"
    return f"P({name})" if criterion.direction == "higher" else f"(1 − P({name}))"


def _kpi(component_id: str, title: str, value_format: str, sql: str, caption: str) -> dict:
    return dict(id=component_id, type="kpi", title=title, format=value_format, sql=sql, caption=caption)


def _overlay_sql(key: str, landmark_kinds: tuple[str, ...]) -> str:
    """Infrastructure that matters for the use case (freeway exits only near the best hexagons), plus the picks."""
    kinds = ", ".join(f"'{kind}'" for kind in landmark_kinds)
    labels = " ".join(f"when '{kind}' then '{label}'" for kind, label in LANDMARK_LABELS.items())
    near_best = (
        f"exists (select 1 from scored_{key} s where s.passes_gates and s.score >= (select quantile_cont(score, 0.97) "
        f"from scored_{key}) and abs(s.lat - i.lat) < 0.05 and abs(s.lon - i.lon) < 0.06)"
    )
    landmarks = (
        f"select lat, lon, case kind {labels} end as layer, name as label from infrastructure i where kind in ({kinds}) "
        f"and (kind <> 'substation' or kv >= {HIGH_VOLTAGE_KV}) and (kind <> 'interchange' or {near_best})"
    )
    picks = f"select lat, lon, 'Top picks' as layer, site as label from picks_{key}"
    return f"{picks} union all select * from ({landmarks} order by kind = 'interchange' limit {MAX_OVERLAY_POINTS})"


def _district_of_picks_sql(region: Region) -> str:
    """Each pick's district is that of the nearest site-grid hexagon; rows keep the use cases in map order."""
    column = region.areas.district
    nearest = (
        f"select p.label, p.use_case, p.case_order, arg_min(s.{column}, (s.lat - p.lat) ^ 2 + (s.lon - p.lon) ^ 2) as district "
        "from all_picks p join sites s on abs(s.lat - p.lat) < 0.01 and abs(s.lon - p.lon) < 0.01 group by 1, 2, 3"
    )
    return f"select district, use_case, count(*) as sites from ({nearest}) group by 1, 2 order by min(case_order), sites desc"


def _pattern_kpis(region: Region, case: UseCase) -> list[dict]:
    """The learned pattern's back-test, or, where too few such sites exist to learn one, how many there are."""
    if not case.pattern:
        return [
            _kpi(
                "known",
                "Data centers known",
                "integer",
                "select count(*) from infrastructure where kind = 'data_center'",
                "PeeringDB facilities and businesses named as data centers",
            ),
            _kpi(
                "pattern",
                "Hexagons holding them",
                "integer",
                "select count(*) from sites where data_centers >= 1",
                "too few to learn a pattern from (15 needed): its weight went to the other criteria",
            ),
        ]
    return [
        _kpi(
            "auc",
            "Pattern back-test",
            "number",
            f"select round(auc, 2) from model_{case.key}",
            f"AUC on held-out {_plural(region.areas.district_label)} for “looks like where {_pattern_noun(case)} already are”",
        ),
        _kpi(
            "known",
            f"Hexagons with {_pattern_noun(case)} today",
            "integer",
            f"select positive_cells from model_{case.key}",
            "what the learned pattern was trained on",
        ),
    ]


def _fact_columns(case: UseCase) -> str:
    columns = [FEATURE_COLUMNS.get(criterion.feature, criterion.feature) for criterion in case.criteria]
    return ", ".join(f"round({column}, 2) as {column}" for column in columns)


def _value_columns(case: UseCase) -> list[str]:
    return [f"{prefix}_{criterion.key}" for criterion in case.criteria for prefix in ("value", "pts")]


def _points_labels(case: UseCase) -> dict[str, str]:
    return {f"pts_{criterion.key}": criterion.label for criterion in case.criteria}


def _points_long(picks: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    columns = [label if label in picks.columns else f"pts_{_slug(label)}" for label in labels]
    long = picks.melt(id_vars=["rank", "site"], value_vars=columns, var_name="criterion", value_name="points")
    long["criterion"] = long.criterion.map(dict(zip(columns, labels, strict=False)))
    long["points"] = long.points.round(1)
    long["criterion_order"] = long.criterion.map({label: index for index, label in enumerate(labels)})
    return long.sort_values(["rank", "criterion_order"])


def _retail_pick(pick: dict) -> dict:
    points = {f"pts_{_slug(label)}": value for label, value in pick["points"].items()}
    return dict(
        rank=pick["rank"],
        site=f"#{pick['rank']} {pick['where']}, {pick['neighbourhood']}",
        lat=pick["lat"],
        lon=pick["lon"],
        score=pick["score"],
        dna_fit_percentile=pick["dna_fit_percentile"],
        huff_captured=pick["huff_captured"],
        cannibalisation_ratio=pick["cannibalisation_ratio"],
        nearest_own_m=pick["nearest_own_m"],
        competitors_nearby=pick["competitors_nearby"],
        p_stays_top=pick["p_stays_top_k"],
        robustness=pick["robustness"],
        **points,
    )


def _retail_verdict(view: dict, brand: str, min_brand_m: float) -> str:
    if view["nearest_own_m"] < min_brand_m:
        return f"ruled out: a {brand} {view['nearest_own_m']:,.0f} m away (min {min_brand_m:,.0f})"
    return f"{view['fit_percentile']}% brand fit"


def _grid_verdict(toolbox: Toolbox, pick: pd.Series, key: str) -> str:
    explained = _checked(toolbox.call("explain_location", dict(lat=pick.lat, lon=pick.lon, use_case=key))).data
    gates = zip(use_case(key, toolbox.region.key).gates, explained["gates"], strict=False)
    failed = [GATE_PHRASES[gate.feature].format(value=result["value"], max=gate.max) for gate, result in gates if not result["passes"]]
    if failed:
        return "ruled out: " + "; ".join(failed)
    return f"beats {explained['better_than_share_of_region']:.0%} of the region"


def _landmark_text(item: dict) -> str:
    kind = LANDMARK_LABELS.get(item["kind"], item["kind"].replace("_", " "))
    return f"{kind} {item['name']} ({item['km']} km)"


def _case_name(key: str, region: Region) -> str:
    return "Coffee shop" if key == RETAIL_KEY else use_case(key, region.key).name


def _area_columns(region: Region) -> dict[str, str]:
    areas = region.areas
    return {areas.district: "district", areas.neighbourhood: "place", areas.postal_code: "postal_code"}


def _plural(word: str) -> str:
    return word[:-1] + "ies" if word.endswith("y") else word + "s"


def _pattern_noun(case: UseCase) -> str:
    return "data centers" if case.pattern == "datacenter" else "250+ warehouse jobs"


def _heaviest(case: UseCase) -> Criterion:
    return max(case.criteria, key=lambda criterion: criterion.weight)


def _sentence(items: tuple | list) -> str:
    text = ", ".join(items)
    return text[:1].upper() + text[1:]


def _slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def _link_or_copy(source: Path, target: Path) -> None:
    """A hard link keeps the store file inside the data folder (the SQL engine reads nothing outside it) at no extra space."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _write(data_dir: Path, name: str, frame: pd.DataFrame) -> None:
    frame.to_parquet(data_dir / f"{name}.parquet", index=False)


def _checked(result):
    if isinstance(result.data, dict) and "error" in result.data:
        raise SystemExit(f"tool error: {result.data['error']}")
    return result


if __name__ == "__main__":
    main()
