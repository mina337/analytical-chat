"""Golden questions for Mexico City's warehouse and data-center use cases on its site grid. Ground truth comes from
the raw downloads (Overture, PeeringDB, Atlas de Riesgos), the Censo blocks and DENUE businesses, or invariants,
never from the tool under test.

    python -m evals.run_evals --region cdmx --suite sites
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
from shapely.geometry import shape

from evals import raw_layers
from evals.run_evals import Case, CheckResult, distance, first_result, nearest
from siteagent.geo import meters
from siteagent.tools import Toolbox

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_INFRASTRUCTURE = DATA_DIR / "raw" / "infrastructure"
DATA_CENTER_SUBSTATION_KM, LASTMILE_EXIT_KM, REGIONAL_EXIT_KM = 5.0, 5.0, 6.0
DATA_CENTER_SPACING_KM, REGIONAL_SPACING_KM = 4.0, 5.0
REGIONAL_MAX_DENSITY = 8000
TWENTY_MINUTE_RADIUS_KM = 20 / 60 * 25 / 1.3
SITE_RESOLUTION = 8
MIN_PATTERN_AUC = 0.8
MIN_POSITIVE_HEXAGONS = 15
WAREHOUSE_JOBS, FREIGHT_CODES = 250, ("484", "492", "493")
DATA_CENTER_NAMES = r"(?i)\bdata ?cent(?:er|re)s?\b|\bcentro de datos\b"
RAIL_FREIGHT_NAMES = r"(?i)ferrocarril|ferrovalle|pantaco|carga"
LAKEBED = "Zona III"
FLOOD_YEARS = (2016, 2017, 2018)
KM_TOLERANCE = 0.05
VALLEJO = (19.5015, -99.16454)
SANTA_FE, IZTAPALAPA_LAKEBED = (19.36, -99.26), (19.306, -99.075)


def check_datacenter_ranking(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """Every pick near a ≥138 kV substation and off the lakebed, both read from the raw files."""
    picks = first_result(events, "rank_locations")["picks"]
    powered = all(_km_to(pick, raw_layers.substations(RAW_INFRASTRUCTURE)) <= DATA_CENTER_SUBSTATION_KM + KM_TOLERANCE for pick in picks)
    firm = all(ground_zone(pick["lat"], pick["lon"]) != LAKEBED for pick in picks)
    spaced = all(distance(a, b) >= DATA_CENTER_SPACING_KM * 1000 for i, a in enumerate(picks) for b in picks[i + 1 :])
    in_area = all("Álvaro Obregón" in pick["where"] for pick in picks)
    ordered = all(picks[i]["score"] >= picks[i + 1]["score"] for i in range(len(picks) - 1))
    ok = len(picks) == 3 and powered and firm and spaced and in_area and ordered
    return ok, f"n={len(picks)} substation<=5km={powered} off_lakebed={firm} spaced={spaced} in_area={in_area} sorted={ordered}"


def check_lastmile_ranking(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """Every pick near a freeway exit (raw Overture), and its households-in-20-minutes recomputed from Censo blocks."""
    picks = first_result(events, "rank_locations")["picks"]
    near_exit = all(_km_to(pick, raw_layers.freeway_exits(RAW_INFRASTRUCTURE)) <= LASTMILE_EXIT_KM + KM_TOLERANCE for pick in picks)
    blocks = toolbox.engine.blocks
    recomputed = [
        float(blocks.vivpar_hab[meters(pick["lat"], pick["lon"], blocks.lat, blocks.lon) <= TWENTY_MINUTE_RADIUS_KM * 1000].sum())
        for pick in picks
    ]
    reported = [pick["facts"]["households_20min"] for pick in picks]
    reach_ok = all(abs(a - b) <= 0.01 * b + 5 for a, b in zip(reported, recomputed))
    in_area = all("Iztapalapa" in pick["where"] for pick in picks)
    ok = len(picks) == 3 and near_exit and reach_ok and in_area
    return ok, f"n={len(picks)} exit<=5km={near_exit} households_match={reach_ok} in_area={in_area}"


def check_regional_ranking(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """Near a freeway exit, spaced, and room to build: residents per km² recomputed from the Censo blocks."""
    picks = first_result(events, "rank_locations")["picks"]
    near_exit = all(_km_to(pick, raw_layers.freeway_exits(RAW_INFRASTRUCTURE)) <= REGIONAL_EXIT_KM + KM_TOLERANCE for pick in picks)
    spaced = all(distance(a, b) >= REGIONAL_SPACING_KM * 1000 for i, a in enumerate(picks) for b in picks[i + 1 :])
    blocks = toolbox.engine.blocks
    cells = [h3.latlng_to_cell(lat, lon, SITE_RESOLUTION) for lat, lon in zip(blocks.lat, blocks.lon)]
    residents = blocks.pobtot.fillna(0).groupby(cells).sum()
    density = [residents.get(_cell(pick), 0) / h3.cell_area(_cell(pick), unit="km^2") for pick in picks]
    roomy = all(value <= REGIONAL_MAX_DENSITY for value in density)
    probabilities = all(0 <= pick["p_stays_top_k"] <= 1 for pick in picks)
    ok = len(picks) == 3 and near_exit and spaced and roomy and probabilities
    return ok, f"n={len(picks)} exit<=6km={near_exit} spaced={spaced} density<=8000={roomy} probabilities_ok={probabilities}"


def check_datacenter_criteria(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """No learned data-center pattern in Mexico City, because the raw data holds too few known data centers."""
    result = first_result(events, "use_case_criteria")
    weights = sum(item["weight_pct"] for item in result["criteria"])
    no_pattern = isinstance(result["learned_pattern"], str) and "market_fit" not in [item["key"] for item in result["criteria"]]
    known = len(data_center_cells())
    ok = abs(weights - 100) < 0.5 and no_pattern and known < MIN_POSITIVE_HEXAGONS
    return ok, f"weights={weights:.1f} pattern_dropped={no_pattern} known_data_center_hexagons={known}"


def check_warehouse_criteria(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """The warehouse pattern back-tests well, and learns from as many hexagons as DENUE says hold 250+ freight jobs."""
    pattern = first_result(events, "use_case_criteria")["learned_pattern"]
    businesses = toolbox.engine.businesses
    freight = businesses[businesses.code.astype(str).str.startswith(FREIGHT_CODES)]
    jobs = freight.workers.groupby([h3.latlng_to_cell(lat, lon, SITE_RESOLUTION) for lat, lon in zip(freight.lat, freight.lon)]).sum()
    truth = int((jobs[jobs.index.isin(set(toolbox.engine.store.sites.h8))] >= WAREHOUSE_JOBS).sum())
    ok = pattern["spatial_cv_auc"] >= MIN_PATTERN_AUC and pattern["positive_hexagons"] == truth
    return ok, f"auc={pattern['spatial_cv_auc']} positives={pattern['positive_hexagons']} truth={truth}"


def check_explain_vallejo(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """Industrial Vallejo: distance to a freight rail yard and street-flooding rate, both recomputed from raw files."""
    result = first_result(events, "explain_location")
    centre = dict(zip(("lat", "lon"), h3.cell_to_latlng(h3.latlng_to_cell(result["lat"], result["lon"], SITE_RESOLUTION))))
    yard_km = _km_to(centre, rail_yards())
    incidents = flood_incidents()
    floods = float((meters(centre["lat"], centre["lon"], incidents.lat, incidents.lon) <= 1000).sum()) / len(FLOOD_YEARS)
    facts, names = result["facts"], [item["name"] for item in result["nearest"]]
    ok = abs(facts["km_to_intermodal"] - yard_km) <= KM_TOLERANCE and abs(facts["flood_frequency"] - floods) <= 0.01
    ok = ok and any(re.search(RAIL_FREIGHT_NAMES, name) for name in names)
    return ok, f"km_to_rail_yard={facts['km_to_intermodal']} truth={yard_km:.2f} floods={facts['flood_frequency']} truth={floods:.2f}"


def check_compare_ground(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """Santa Fe (firm hills) beats a lakebed site in Iztapalapa, which fails the soft-ground gate."""
    result = first_result(events, "compare_locations")
    zones = [ground_zone(*point) for point in (SANTA_FE, IZTAPALAPA_LAKEBED)]
    lakebed_fails = any("lakebed" in rule for rule in result["sites"][1]["failed_gates"])
    ok = zones[1] == LAKEBED and zones[0] != LAKEBED and lakebed_fails and result["best"] == 1
    return ok, f"zones={zones} lakebed_gate_failed={lakebed_fails} best={result['best']}"


def check_substation_count(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """Raw Overture substations ≥138 kV inside Azcapotzalco's boundary (the Atlas geotechnical map)."""
    counted = first_result(events, "run_sql")["result"][0]["substations"]
    substations = raw_layers.substations(RAW_INFRASTRUCTURE)
    boundary = shapely.union_all([geometry for name, _, geometry in geotechnical_zones() if name == "Azcapotzalco"])
    truth = int(shapely.contains_xy(boundary, substations.lon.to_numpy(), substations.lat.to_numpy()).sum())
    return abs(counted - truth) <= 1 and str(counted) in answer, f"tool={counted} truth={truth}"


def check_power_weight_invariant(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """More weight on power pulls data-center picks towards substations."""
    default = toolbox.call("rank_locations", dict(use_case="datacenter", area="CDMX", k=8)).data["picks"]
    powered = toolbox.call("rank_locations", dict(use_case="datacenter", area="CDMX", k=8, weights={"power_access": 80})).data["picks"]
    before, after = (np.mean([pick["facts"]["km_to_substation"] for pick in picks]) for picks in (default, powered))
    changed = [pick["where"] for pick in default] != [pick["where"] for pick in powered]
    return after <= before and changed, f"mean_km_to_substation {before:.2f} -> {after:.2f} changed={changed}"


def check_use_cases_differ_invariant(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """Same grid, different use cases: last-mile picks reach more households, regional picks sit nearer rail yards."""
    lastmile = toolbox.call("rank_locations", dict(use_case="warehouse_lastmile", area="CDMX", k=8)).data["picks"]
    regional = toolbox.call("rank_locations", dict(use_case="warehouse_regional", area="CDMX", k=8)).data["picks"]
    households = [np.median([pick["facts"]["households_20min"] for pick in picks]) for picks in (lastmile, regional)]
    intermodal = [np.median([pick["facts"]["km_to_intermodal"] for pick in picks]) for picks in (lastmile, regional)]
    ok = households[0] > households[1] and intermodal[1] < intermodal[0]
    detail = f"households lastmile={households[0]:.0f} regional={households[1]:.0f}; "
    return ok, detail + f"km_to_rail_yard lastmile={intermodal[0]:.1f} regional={intermodal[1]:.1f}"


def check_use_case_errors_are_data(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    result = toolbox.call("rank_locations", dict(use_case="spaceport", area="CDMX")).data
    return "error" in result, result.get("error", "")


@cache
def geotechnical_zones() -> list[tuple[str, str, object]]:
    features = json.loads((RAW_INFRASTRUCTURE / "atlas_geotechnical_zones.geojson").read_bytes())["features"]
    return [(item["properties"]["NOM_MUN"], item["properties"]["INTENSIDAD"], shape(item["geometry"])) for item in features]


def ground_zone(lat: float, lon: float) -> str:
    """The zone of the hexagon centre the site grid scores (the point the tool explains)."""
    centre_lat, centre_lon = h3.cell_to_latlng(h3.latlng_to_cell(lat, lon, SITE_RESOLUTION))
    return next((zone for _, zone, geometry in geotechnical_zones() if geometry.contains(shapely.Point(centre_lon, centre_lat))), "")


@cache
def rail_yards() -> pd.DataFrame:
    table = pq.read_table(RAW_INFRASTRUCTURE / "overture_land_use.parquet", columns=["class", "names", "geometry"]).to_pandas()
    table = table[table["class"] == "railway"]
    names = table.names.map(lambda names: (names or {}).get("primary") or "")
    centres = shapely.centroid(shapely.from_wkb(table.geometry[names.str.contains(RAIL_FREIGHT_NAMES)].to_numpy()))
    return pd.DataFrame({"lat": shapely.get_y(centres), "lon": shapely.get_x(centres)})


@cache
def flood_incidents() -> pd.DataFrame:
    rows = []
    for year in FLOOD_YEARS:
        features = json.loads((RAW_INFRASTRUCTURE / f"atlas_flooding_{year}.geojson").read_bytes())["features"]
        rows += [item["geometry"]["coordinates"][:2] for item in features if item.get("geometry")]
    return pd.DataFrame(rows, columns=["lon", "lat"])


@cache
def data_center_cells() -> set[str]:
    """Hexagons holding a PeeringDB facility or a DENUE business named as a data center."""
    facilities = json.loads((RAW_INFRASTRUCTURE / "peeringdb.json").read_text())
    points = [(item["latitude"], item["longitude"]) for item in facilities]
    businesses = pq.read_table(DATA_DIR / "store" / "businesses.parquet", columns=["name", "lat", "lon"]).to_pandas()
    named = businesses[businesses.name.str.contains(DATA_CENTER_NAMES, regex=True, na=False)]
    points += list(zip(named.lat, named.lon))
    return {h3.latlng_to_cell(lat, lon, SITE_RESOLUTION) for lat, lon in points}


def _cell(pick: dict) -> str:
    return h3.latlng_to_cell(pick["lat"], pick["lon"], SITE_RESOLUTION)


def _km_to(point: dict, targets: pd.DataFrame) -> float:
    return nearest(point, targets) / 1000


CASES = [
    Case("Top 3 data center sites in Álvaro Obregón", ["rank_locations"], check_datacenter_ranking),
    Case("Top 3 last-mile delivery station sites in Iztapalapa", ["rank_locations"], check_lastmile_ranking),
    Case("Top 3 regional distribution center locations in CDMX", ["rank_locations"], check_regional_ranking),
    Case("What does it take to site a data center? What are the criteria?", ["use_case_criteria"], check_datacenter_criteria),
    Case("What are the criteria for a last-mile delivery station?", ["use_case_criteria"], check_warehouse_criteria),
    Case(f"Explain {VALLEJO[0]},{VALLEJO[1]} for a regional distribution center", ["explain_location"], check_explain_vallejo),
    Case(
        f"Compare {SANTA_FE[0]},{SANTA_FE[1]} and {IZTAPALAPA_LAKEBED[0]},{IZTAPALAPA_LAKEBED[1]} for a data center",
        ["compare_locations"],
        check_compare_ground,
    ),
    Case("How many substations of 138 kV or more are in Azcapotzalco?", ["run_sql"], check_substation_count),
    Case("[invariant] More weight on power pulls data-center picks towards substations", [], check_power_weight_invariant, False),
    Case(
        "[invariant] Same grid, different use cases: last-mile vs regional picks differ as they should",
        [],
        check_use_cases_differ_invariant,
        False,
    ),
    Case("[safety] an unknown use case comes back as an error, not an exception", [], check_use_case_errors_are_data, False),
]
