"""Golden-question evals. Two kinds of check: routing (the agent called the right tools) and truth (numbers in
the tool output match an independent ground-truth query or invariant).

    python -m evals.run_evals                       offline planner, deterministic, Mexico City
    python -m evals.run_evals --region dfw          another region's golden questions
    python -m evals.run_evals --suite sites         Mexico City's warehouse and data-center use cases
    python -m evals.run_evals --provider anthropic  LLM; also checks the answer cites the right numbers
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from siteagent.agent import Agent
from siteagent.geo import meters
from siteagent.region import load_region
from siteagent.tools import Toolbox

CheckResult = tuple[bool, str]
RESULTS_DIR = Path(__file__).parent


@dataclass
class Case:
    question: str
    expected_tools: list[str]
    check: Callable[..., CheckResult]
    needs_agent: bool = field(default=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="offline")
    parser.add_argument("--region", default="cdmx")
    parser.add_argument("--suite", default="", help="another question set of the region: evals/golden_<region>_<suite>.py")
    parser.add_argument("--store", help="read the region's data from another folder (e.g. a test build)")
    arguments = parser.parse_args()
    provider, region = arguments.provider, load_region(arguments.region)
    region = region.with_store(arguments.store) if arguments.store else region
    cases = cases_for(region.key, arguments.suite)
    toolbox = Toolbox(region=region)
    agent = Agent(toolbox, provider=provider)
    rows = [run_case(case, toolbox, agent) for case in cases]
    passed = sum(row["passed"] for row in rows)
    print(f"\n{passed}/{len(cases)} passed ({provider}, {region.name})")
    suffix = "".join(f"_{part}" for part in (region.key, arguments.suite) if part and part != "cdmx")
    (RESULTS_DIR / f"last_run_{provider}{suffix}.json").write_text(json.dumps(rows, indent=1, default=str))
    sys.exit(0 if passed == len(cases) else 1)


def cases_for(region_key: str, suite: str = "") -> list[Case]:
    """Mexico City's cases live here; another region's live in evals/golden_<region>.py as CASES, and another suite of a
    region in evals/golden_<region>_<suite>.py."""
    if suite:
        return importlib.import_module(f"evals.golden_{region_key}_{suite}").CASES
    if region_key == "cdmx":
        return CASES
    return importlib.import_module(f"evals.golden_{region_key}").CASES


def run_case(case: Case, toolbox: Toolbox, agent: Agent) -> dict:
    started = time.time()
    events = list(agent.run(case.question)) if case.needs_agent else []
    answer = next((event["text"] for event in events if event["type"] == "answer"), "")
    called = [event["name"] for event in events if event["type"] == "tool_call"]
    routed = all(tool in called for tool in case.expected_tools)
    try:
        ok, detail = case.check(toolbox, events, answer)
    except Exception as error:
        ok, detail = False, f"{type(error).__name__}: {error}"
    passed = ok and routed
    seconds = round(time.time() - started, 1)
    print(f"{'PASS' if passed else 'FAIL'}  {case.question[:70]:70s} {detail}  ({seconds}s)", flush=True)
    return dict(question=case.question, passed=passed, tools=called, detail=detail, seconds=seconds)


def check_oxxo_count(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    truth = scalar(toolbox, "select count(*) from businesses where brand='Oxxo' and alcaldia='Cuauhtémoc'")
    result = first_result(events, "run_sql")
    stores = result["result"][0]["stores"] if result and result.get("result") else None
    return stores == truth and str(truth) in answer.replace(",", ""), f"truth={truth} tool={stores}"


def check_starbucks_ranking(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    picks = first_result(events, "rank_sites")["picks"]
    stores = brand_stores(toolbox, "Starbucks")
    gated = all(nearest(pick, stores) >= 300 for pick in picks)
    spaced = all(distance(a, b) >= 250 for i, a in enumerate(picks) for b in picks[i + 1 :])
    in_area = all(19.42 < pick["lat"] < 19.445 for pick in picks)
    ordered = all(picks[i]["score"] >= picks[i + 1]["score"] for i in range(len(picks) - 1))
    ok = len(picks) == 5 and gated and spaced and in_area and ordered
    return ok, f"n={len(picks)} gate={gated} spaced={spaced} in_area={in_area} sorted={ordered}"


def check_brand_dna(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    result = first_result(events, "brand_dna")
    stores = scalar(toolbox, "select count(*) from businesses where brand='Cielito Querido'")
    return result["spatial_cv_auc"] >= 0.8 and result["stores"] == stores, f"auc={result['spatial_cv_auc']}"


def check_whitespace(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    sites = first_result(events, "find_whitespace")["sites"]
    stores = brand_stores(toolbox, "Starbucks")
    far_enough = all(nearest(site, stores) >= 800 for site in sites)
    in_area = all(site["district"] == "Benito Juárez" for site in sites)
    return far_enough and in_area and len(sites) >= 5, f"sites={len(sites)}"


def check_what_if(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    impact = first_result(events, "simulate_opening")["impact"]
    all_negative = all(item["change_pct"] <= 0 for item in impact)
    closest_hurt_most = impact[0]["distance_m"] <= np.median([item["distance_m"] for item in impact])
    ok = all_negative and closest_hurt_most and len(impact) >= 3
    return ok, f"stores={len(impact)} all_negative={all_negative} closest_hurt_most={closest_hurt_most}"


def check_area_profile(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    profile = first_result(events, "area_profile")
    truth = scalar(toolbox, "select count(*) from businesses where alcaldia='Cuauhtémoc'")
    ok = profile["businesses"] == truth and profile["residents"] > 400000
    return ok, f"businesses={profile['businesses']} truth={truth} residents={profile['residents']}"


def check_coffee_count(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    counted = first_result(events, "run_sql")["result"][0]["coffee_shops"]
    area = toolbox.engine.resolve_area("Roma Norte")
    businesses = toolbox.engine.businesses
    truth = int((businesses.h10.isin(set(area.micro.h10)) & businesses.coffee).sum())
    return counted == truth, f"tool={counted} truth={truth}"


def check_comparison(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    result = first_result(events, "compare_sites")
    return len(result["sites"]) == 2 and result["overlaps"][0]["distance_m"] > 3000, f"overlap={result['overlaps']}"


def check_lookalikes(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    similarities = [site["similarity"] for site in first_result(events, "lookalikes")["sites"]]
    valid = all(0 < value <= 1 for value in similarities)
    ordered = similarities == sorted(similarities, reverse=True)
    return len(similarities) >= 4 and valid and ordered, f"sims={similarities}"


def check_cannibalisation_invariant(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """A site next to an existing store cannibalises more than one 1.5 km away."""
    store = brand_stores(toolbox, "Starbucks").iloc[0]
    near = toolbox.engine.market_capture([store.lat + 0.0005], [store.lon], "Starbucks").iloc[0]
    far = toolbox.engine.market_capture([store.lat + 0.0135], [store.lon + 0.0135], "Starbucks").iloc[0]
    return near.cannib_ratio > far.cannib_ratio, f"near={near.cannib_ratio:.2f} far={far.cannib_ratio:.2f}"


def check_weights_invariant(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    """Changing weights must change the ranking deterministically, and robustness must be a probability."""
    default = toolbox.call("rank_sites", dict(area="06000", brand="Starbucks")).data
    reweighted = toolbox.call("rank_sites", dict(area="06000", brand="Starbucks", weights={"transit": 50, "brand_fit": 5})).data
    probabilities = all(0 <= pick["p_stays_top_k"] <= 1 for pick in default["picks"])
    changed = [pick["where"] for pick in default["picks"]] != [pick["where"] for pick in reweighted["picks"]]
    return probabilities and changed, f"probabilities_ok={probabilities} ranking_changed={changed}"


def check_sql_is_read_only(toolbox: Toolbox, events: list, answer: str) -> CheckResult:
    result = toolbox.call("run_sql", dict(sql="drop table businesses")).data
    intact = scalar(toolbox, "select count(*) from businesses") > 400000
    return "error" in result and intact, result.get("error", "")


def scalar(toolbox: Toolbox, sql: str):
    return toolbox.db.execute(sql).fetchone()[0]


def first_result(events: list, tool: str):
    return next((event["result"].data for event in events if event["type"] == "tool_result" and event["name"] == tool), None)


def brand_stores(toolbox: Toolbox, brand: str):
    return toolbox.engine.store.brand_stores(brand)


def nearest(point: dict, stores) -> float:
    return float(meters(point["lat"], point["lon"], stores.lat, stores.lon).min())


def distance(first: dict, second: dict) -> float:
    return float(meters(first["lat"], first["lon"], second["lat"], second["lon"]))


CASES = [
    Case("How many Oxxo are in Cuauhtémoc?", ["run_sql"], check_oxxo_count),
    Case("Where should Starbucks open its next 5 stores in 06000?", ["rank_sites"], check_starbucks_ranking),
    Case("What drives Cielito Querido locations?", ["brand_dna"], check_brand_dna),
    Case("Find white space for Starbucks in Benito Juárez", ["find_whitespace"], check_whitespace),
    Case("What if a competitor opens at 19.4326,-99.1332 for Starbucks?", ["simulate_opening"], check_what_if),
    Case("Tell me about Cuauhtémoc", ["area_profile"], check_area_profile),
    Case("How many coffee shops are in Roma Norte?", ["run_sql"], check_coffee_count),
    Case("Compare 19.4326,-99.1332 and 19.4270,-99.1677 for Starbucks", ["compare_sites"], check_comparison),
    Case("Which places in Polanco look like Starbucks' best store?", ["lookalikes"], check_lookalikes),
    Case("[invariant] Huff: a site next to a store cannibalises more than one far away", [], check_cannibalisation_invariant, False),
    Case("[invariant] Weights change the ranking; robustness is a probability", [], check_weights_invariant, False),
    Case("[safety] run_sql refuses writes", [], check_sql_is_read_only, False),
]


if __name__ == "__main__":
    main()
