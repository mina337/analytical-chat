"""Golden questions for Dallas–Fort Worth: the Mexico City set re-asked with DFW places and distances (all of
Mexico City's distances × 5), then the warehouse and data-center use cases on the shared site grid. Ground truth comes
from independent SQL, the raw downloads (Overture, BTS, Census blocks) or invariants, never from the tool under test.

    python -m evals.run_evals --region dfw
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

from evals.run_evals import Case, CheckResult, brand_stores, distance, first_result, nearest, scalar
from siteagent.geo import meters
from siteagent.tools import Toolbox

GATE_M, SPACING_M, WHITESPACE_GATE_M = 1500, 1250, 4000
MIN_DNA_AUC = 0.7
RAW_INFRASTRUCTURE = Path(__file__).resolve().parent.parent / "data" / "raw" / "dfw" / "infrastructure"
DATA_CENTER_SUBSTATION_KM, LASTMILE_EXIT_KM, REGIONAL_EXIT_KM = 5.0, 6.0, 8.0
DATA_CENTER_SPACING_KM, REGIONAL_SPACING_KM = 5.0, 8.0
TWENTY_MINUTE_RADIUS_KM = 20 / 60 * 50 / 1.3
MIN_PATTERN_AUC = 0.8
KM_TOLERANCE = 0.05
COUNT_TOLERANCE = 0.03


def check_brand_count(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    truth = scalar(toolbox, "select count(*) from businesses where brand='7-Eleven' and county='Dallas'")
    result = first_result(events, "run_sql")
    stores = result["result"][0]["stores"] if result and result.get("result") else None
    return stores == truth and str(truth) in answer.replace(",", ""), f"truth={truth} tool={stores}"


def check_ranking(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    picks = first_result(events, "rank_sites")["picks"]
    stores = brand_stores(toolbox, "Starbucks")
    gated = all(nearest(pick, stores) >= GATE_M for pick in picks)
    spaced = all(distance(a, b) >= SPACING_M for i, a in enumerate(picks) for b in picks[i + 1 :])
    county_cells = set(toolbox.engine.resolve_area("Collin").micro.h10)
    in_area = all(h3.latlng_to_cell(pick["lat"], pick["lon"], 10) in county_cells for pick in picks)
    ordered = all(picks[i]["score"] >= picks[i + 1]["score"] for i in range(len(picks) - 1))
    ok = len(picks) == 5 and gated and spaced and in_area and ordered
    return ok, f"n={len(picks)} gate={gated} spaced={spaced} in_area={in_area} sorted={ordered}"


def check_brand_dna(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    result = first_result(events, "brand_dna")
    stores = scalar(toolbox, "select count(*) from businesses where brand='Starbucks'")
    return result["spatial_cv_auc"] >= MIN_DNA_AUC and result["stores"] == stores, f"auc={result['spatial_cv_auc']} stores={stores}"


def check_whitespace(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    sites = first_result(events, "find_whitespace")["sites"]
    stores = brand_stores(toolbox, "Starbucks")
    far_enough = all(nearest(site, stores) >= WHITESPACE_GATE_M for site in sites)
    in_area = all(site["district"] == "Tarrant" for site in sites)
    return far_enough and in_area and len(sites) >= 3, f"sites={len(sites)} far={far_enough} in_area={in_area}"


def check_what_if(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    impact = first_result(events, "simulate_opening")["impact"]
    all_negative = all(item["change_pct"] <= 0 for item in impact)
    closest_hurt_most = bool(impact) and impact[0]["distance_m"] <= np.median([item["distance_m"] for item in impact])
    ok = all_negative and closest_hurt_most and len(impact) >= 3
    return ok, f"stores={len(impact)} all_negative={all_negative} closest_hurt_most={closest_hurt_most}"


def check_area_profile(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    profile = first_result(events, "area_profile")
    truth = scalar(toolbox, "select count(*) from businesses where county='Tarrant'")
    residents = scalar(toolbox, "select sum(pobtot) from blocks where nom_mun='Tarrant'")
    ok = profile["businesses"] == truth and abs(profile["residents"] - residents) <= 0.01 * residents
    return ok, f"businesses={profile['businesses']} truth={truth} residents={profile['residents']} truth={int(residents)}"


def check_coffee_count(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    counted = first_result(events, "run_sql")["result"][0]["coffee_shops"]
    area = toolbox.engine.resolve_area("Frisco")
    businesses = toolbox.engine.businesses
    truth = int((businesses.h10.isin(set(area.micro.h10)) & businesses.coffee).sum())
    return counted == truth, f"tool={counted} truth={truth}"


def check_comparison(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    result = first_result(events, "compare_sites")
    return len(result["sites"]) == 2 and result["overlaps"][0]["distance_m"] > 15000, f"overlap={result['overlaps']}"


def check_lookalikes(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    similarities = [site["similarity"] for site in first_result(events, "lookalikes")["sites"]]
    valid = all(0 < value <= 1 for value in similarities)
    ordered = similarities == sorted(similarities, reverse=True)
    return len(similarities) >= 4 and valid and ordered, f"sims={similarities}"


def check_cannibalisation_invariant(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """A site next to an existing store cannibalises more than one 7.5 km away."""
    store = brand_stores(toolbox, "Starbucks").iloc[0]
    near = toolbox.engine.market_capture([store.lat + 0.0025], [store.lon], "Starbucks").iloc[0]
    far = toolbox.engine.market_capture([store.lat + 0.0675], [store.lon + 0.0756], "Starbucks").iloc[0]
    return near.cannib_ratio > far.cannib_ratio, f"near={near.cannib_ratio:.2f} far={far.cannib_ratio:.2f}"


def check_weights_invariant(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    default = toolbox.call("rank_sites", dict(area="Plano", brand="Starbucks")).data
    reweighted = toolbox.call("rank_sites", dict(area="Plano", brand="Starbucks", weights={"transit": 50, "brand_fit": 5})).data
    probabilities = all(0 <= pick["p_stays_top_k"] <= 1 for pick in default["picks"])
    changed = [pick["where"] for pick in default["picks"]] != [pick["where"] for pick in reweighted["picks"]]
    return probabilities and changed, f"probabilities_ok={probabilities} ranking_changed={changed}"


def check_sql_is_read_only(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    result = toolbox.call("run_sql", dict(sql="drop table businesses")).data
    intact = scalar(toolbox, "select count(*) from businesses") > 0
    return "error" in result and intact, result.get("error", "")


def check_datacenter_ranking(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    picks = first_result(events, "rank_locations")["picks"]
    powered = all(_km_to(pick, raw_substations()) <= DATA_CENTER_SUBSTATION_KM + KM_TOLERANCE for pick in picks)
    spaced = all(distance(a, b) >= DATA_CENTER_SPACING_KM * 1000 for i, a in enumerate(picks) for b in picks[i + 1 :])
    in_area = all("Collin County" in pick["where"] for pick in picks)
    ordered = all(picks[i]["score"] >= picks[i + 1]["score"] for i in range(len(picks) - 1))
    ok = len(picks) == 5 and powered and spaced and in_area and ordered
    return ok, f"n={len(picks)} substation<=5km={powered} spaced={spaced} in_area={in_area} sorted={ordered}"


def check_lastmile_ranking(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """Every pick near a freeway exit (raw Overture), and its households-in-20-minutes recomputed from Census blocks."""
    picks = first_result(events, "rank_locations")["picks"]
    near_exit = all(_km_to(pick, raw_exits()) <= LASTMILE_EXIT_KM + KM_TOLERANCE for pick in picks)
    blocks = toolbox.engine.blocks
    recomputed = [
        float(blocks.vivpar_hab[meters(pick["lat"], pick["lon"], blocks.lat, blocks.lon) <= TWENTY_MINUTE_RADIUS_KM * 1000].sum())
        for pick in picks
    ]
    reported = [pick["facts"]["households_20min"] for pick in picks]
    reach_ok = all(abs(a - b) <= 0.01 * b + 5 for a, b in zip(reported, recomputed))
    ok = len(picks) == 5 and near_exit and reach_ok
    return ok, f"n={len(picks)} exit<=6km={near_exit} households_match={reach_ok}"


def check_regional_ranking(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    picks = first_result(events, "rank_locations")["picks"]
    near_exit = all(_km_to(pick, raw_exits()) <= REGIONAL_EXIT_KM + KM_TOLERANCE for pick in picks)
    spaced = all(distance(a, b) >= REGIONAL_SPACING_KM * 1000 for i, a in enumerate(picks) for b in picks[i + 1 :])
    probabilities = all(0 <= pick["p_stays_top_k"] <= 1 for pick in picks)
    ok = len(picks) == 3 and near_exit and spaced and probabilities
    return ok, f"n={len(picks)} exit<=8km={near_exit} spaced={spaced} probabilities_ok={probabilities}"


def check_datacenter_criteria(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    result = first_result(events, "use_case_criteria")
    weights = sum(item["weight_pct"] for item in result["criteria"])
    pattern = result["learned_pattern"]
    known = scalar(toolbox, "select count(*) from sites where data_centers >= 1")
    ok = abs(weights - 100) < 0.5 and pattern["spatial_cv_auc"] >= MIN_PATTERN_AUC and pattern["positive_hexagons"] == known
    return ok, f"weights={weights:.1f} auc={pattern['spatial_cv_auc']} positives={pattern['positive_hexagons']} truth={known}"


def check_explain_alliance(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """The hexagon's distance to the BTS intermodal terminal, recomputed from the raw BTS file."""
    result = first_result(events, "explain_location")
    centre = dict(zip(("lat", "lon"), h3.cell_to_latlng(h3.latlng_to_cell(result["lat"], result["lon"], 8))))
    truth = _km_to(centre, raw_intermodal())
    reported = result["facts"]["km_to_intermodal"]
    names = [item["name"] for item in result["nearest"]]
    ok = abs(reported - truth) <= KM_TOLERANCE and any("Alliance" in name for name in names)
    return ok, f"km_to_intermodal={reported} truth={truth:.2f} nearest={names}"


def check_compare_terminals(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    result = first_result(events, "compare_locations")
    near_terminals = all(site["facts"]["km_to_intermodal"] <= 1.5 for site in result["sites"])
    apart = result["distances"][0]["km"]
    ok = len(result["sites"]) == 2 and near_terminals and 70 <= apart <= 78
    return ok, f"near_terminals={near_terminals} km_apart={apart} best={result['best']}"


def check_substation_count(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """Raw Overture substations ≥138 kV, placed in a county by their nearest Census block."""
    counted = first_result(events, "run_sql")["result"][0]["substations"]
    substations = raw_substations()
    blocks = toolbox.engine.blocks
    nearest_block = [
        int(np.argmin(meters(lat, lon, blocks.lat.to_numpy(), blocks.lon.to_numpy()))) for lat, lon in zip(substations.lat, substations.lon)
    ]
    truth = int((blocks.nom_mun.to_numpy()[nearest_block] == "Dallas").sum())
    return abs(counted - truth) <= COUNT_TOLERANCE * truth and str(counted) in answer, f"tool={counted} truth={truth}"


def check_power_weight_invariant(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """More weight on power pulls data-center picks towards substations."""
    default = toolbox.call("rank_locations", dict(use_case="datacenter", area="DFW", k=8)).data["picks"]
    powered = toolbox.call("rank_locations", dict(use_case="datacenter", area="DFW", k=8, weights={"power_access": 80})).data["picks"]
    before, after = (np.mean([pick["facts"]["km_to_substation"] for pick in picks]) for picks in (default, powered))
    changed = [pick["where"] for pick in default] != [pick["where"] for pick in powered]
    return after <= before and changed, f"mean_km_to_substation {before:.2f} -> {after:.2f} changed={changed}"


def check_use_cases_differ_invariant(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """Same grid, different use cases: last-mile picks reach more households, regional picks sit nearer rail terminals."""
    lastmile = toolbox.call("rank_locations", dict(use_case="warehouse_lastmile", area="DFW", k=8)).data["picks"]
    regional = toolbox.call("rank_locations", dict(use_case="warehouse_regional", area="DFW", k=8)).data["picks"]
    households = [np.median([pick["facts"]["households_20min"] for pick in picks]) for picks in (lastmile, regional)]
    intermodal = [np.median([pick["facts"]["km_to_intermodal"] for pick in picks]) for picks in (lastmile, regional)]
    ok = households[0] > households[1] and intermodal[1] < intermodal[0]
    detail = f"households lastmile={households[0]:.0f} regional={households[1]:.0f}; "
    return ok, detail + f"km_to_intermodal lastmile={intermodal[0]:.1f} regional={intermodal[1]:.1f}"


def check_use_case_errors_are_data(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    result = toolbox.call("rank_locations", dict(use_case="spaceport", area="DFW")).data
    return "error" in result, result.get("error", "")


@cache
def raw_substations() -> pd.DataFrame:
    table = pq.read_table(RAW_INFRASTRUCTURE / "overture_infrastructure.parquet", columns=["class", "source_tags", "geometry"]).to_pandas()
    table = table[table["class"] == "substation"]
    kilovolts = table.source_tags.map(
        lambda pairs: max((float(value) for value in re.findall(r"\d+", dict(pairs or []).get("voltage", ""))), default=0) / 1000
    )
    centres = shapely.centroid(shapely.from_wkb(table.geometry[kilovolts >= 138].to_numpy()))
    return pd.DataFrame({"lat": shapely.get_y(centres), "lon": shapely.get_x(centres)})


@cache
def raw_exits() -> pd.DataFrame:
    table = pq.read_table(RAW_INFRASTRUCTURE / "overture_infrastructure.parquet", columns=["class", "geometry"]).to_pandas()
    points = shapely.from_wkb(table.geometry[table["class"] == "motorway_junction"].to_numpy())
    return pd.DataFrame({"lat": shapely.get_y(points), "lon": shapely.get_x(points)})


@cache
def raw_intermodal() -> pd.DataFrame:
    terminals = json.loads((RAW_INFRASTRUCTURE / "intermodal.json").read_text())
    return pd.DataFrame([dict(lat=item["geometry"]["y"], lon=item["geometry"]["x"]) for item in terminals])


def _km_to(point: dict, targets: pd.DataFrame) -> float:
    return nearest(point, targets) / 1000


CASES = [
    Case("How many 7-Eleven are in Dallas County?", ["run_sql"], check_brand_count),
    Case("Where should Starbucks open its next 5 stores in Collin?", ["rank_sites"], check_ranking),
    Case("What drives Starbucks locations?", ["brand_dna"], check_brand_dna),
    Case("Find white space for Starbucks in Tarrant", ["find_whitespace"], check_whitespace),
    Case("What if a competitor opens at 32.7767,-96.797 for Starbucks?", ["simulate_opening"], check_what_if),
    Case("Tell me about Tarrant", ["area_profile"], check_area_profile),
    Case("How many coffee shops are in Frisco?", ["run_sql"], check_coffee_count),
    Case("Compare 33.02,-96.70 and 32.75,-97.33 for Starbucks", ["compare_sites"], check_comparison),
    Case("Which places in Arlington look like Starbucks' best store?", ["lookalikes"], check_lookalikes),
    Case("[invariant] Huff: a site next to a store cannibalises more than one far away", [], check_cannibalisation_invariant, False),
    Case("[invariant] Weights change the ranking; robustness is a probability", [], check_weights_invariant, False),
    Case("[safety] run_sql refuses writes", [], check_sql_is_read_only, False),
    Case("Where should we build a data center in Collin?", ["rank_locations"], check_datacenter_ranking),
    Case("Best last-mile delivery station sites in Dallas County", ["rank_locations"], check_lastmile_ranking),
    Case("Top 3 regional distribution center locations in DFW", ["rank_locations"], check_regional_ranking),
    Case("What does it take to site a data center? What are the criteria?", ["use_case_criteria"], check_datacenter_criteria),
    Case("Explain 32.99,-97.35 for a regional distribution center", ["explain_location"], check_explain_alliance),
    Case("Compare 32.99,-97.35 and 32.62,-96.69 for a distribution center", ["compare_locations"], check_compare_terminals),
    Case("How many substations of 138 kV or more are in Dallas County?", ["run_sql"], check_substation_count),
    Case("[invariant] More weight on power pulls data-center picks towards substations", [], check_power_weight_invariant, False),
    Case(
        "[invariant] Same grid, different use cases: last-mile vs regional picks differ as they should",
        [],
        check_use_cases_differ_invariant,
        False,
    ),
    Case("[safety] an unknown use case comes back as an error, not an exception", [], check_use_case_errors_are_data, False),
]
