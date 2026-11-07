"""Markdown answers written from tool data by the offline planner."""

from __future__ import annotations

import json

COMPARISON_ROWS = [
    "corner", "daytime_workers", "residents", "coffee_shops", "fit_percentile", "huff_captured",
    "cannibalisation_ratio", "nearest_own_m", "confidence",
]  # fmt: skip
MAX_RAW_CHARS = 3000


def compose(outputs: list) -> str:
    parts = []
    for name, result in outputs:
        data = result.data
        if isinstance(data, dict) and "error" in data:
            parts.append(f"⚠️ {data['error']}")
        else:
            parts.append(WRITERS.get(name, raw_json)(data))
    return "\n\n".join(parts)


def area_profile(data: dict) -> str:
    specialities = ", ".join(f"{item['activity'].lower()} (×{item['lq']})" for item in data["specialities"][:4])
    chains = ", ".join(f"{brand} {count}" for brand, count in list(data["brands"].items())[:5]) or "none detected"
    return (
        f"**{data['area']}** – {data['businesses']:,} businesses on ~{data['approx_km2']} km² "
        f"({data['per_km2']:,}/km² vs city {data['city_per_km2']:,}), ~{data['daytime_workers']:,} daytime workers "
        f"and {data['residents']:,} residents. Avg schooling {data['avg_schooling']} yrs (city {data['city_avg_schooling']}); "
        f"{int(data['car_share'] * 100)}% of households own a car. {data['street_vendor_share'] * 100:.1f}% of units are "
        f"semi-fixed stalls and {data['opened_since_2024'] * 100:.0f}% of records are from 2024+. "
        f"It is unusually concentrated in: {specialities}. Chains present: {chains}."
    )


def rank_sites(data: dict) -> str:
    rows = ["| # | Where | Score · fit | Net capture | Robust |", "|---|---|---|---|---|"]
    rows += [_pick_row(pick) for pick in data["picks"]]
    fragile = [str(pick["rank"]) for pick in data["picks"] if pick["robustness"] == "fragile"]
    fragile_note = (
        f"\n\n⚠️ Pick(s) {', '.join(fragile)} are fragile – they drop out of the top list under modest weight changes." if fragile else ""
    )
    header = (
        f"**{data['brand']} in {data['area']}** – {data['candidates']} candidate cells, "
        f"{data['gated_out']} removed by the gate ({data['gate']}).\n\n"
    )
    not_measured = "\n\n_Not measured: " + ", ".join(data["not_measured"]) + "._"
    return header + "\n".join(rows) + _why_first(data["picks"]) + fragile_note + not_measured


def find_whitespace(data: dict) -> str:
    lines = "\n".join(
        f"{i}. **{site['where']}** ({site['colonia']}, {site['alcaldia']}) – DNA fit p{site['dna_fit_percentile']}, "
        f"nearest {data['brand']} {site['nearest_own_m']:,} m"
        for i, site in enumerate(data["sites"], start=1)
    )
    return f"**White space for {data['brand']} in {data['area']}** ({data['rule']}):\n\n{lines}"


def brand_dna(data: dict) -> str:
    positive = ", ".join(item.lower() for item in data["strongest_positive"])
    negative = ", ".join(item.lower() for item in data["strongest_negative"])
    return (
        f"**{data['brand']} location DNA** – learned from {data['stores']} stores ({data['cells_with_store']} cells) "
        f"vs {data['cells_compared']:,} urban cells. Spatial-CV AUC **{data['spatial_cv_auc']}** ({data['model']}); "
        f"the top 10% of cells by fit contain {int(data['share_of_stores_in_top10pct_cells'] * 100)}% of its stores.\n\n"
        f"Opens where there is more: {positive}.\nAvoids: {negative}."
    )


def profile_site(data: dict) -> str:
    transit = data["nearest_transit"][0]
    text = (
        f"**{data['corner']}** (400 m): {data['businesses']:,} businesses, ~{data['daytime_workers']:,} workers, "
        f"{data['residents']:,} residents, {data['coffee_shops']} coffee shops, {data['hotels']} hotels, "
        f"{data['culture']} cultural venues; nearest transit {transit['name']} ({transit['m']} m). "
        f"Data confidence {data['confidence']}."
    )
    if data.get("brand"):
        drivers = ", ".join(driver["feature"].lower() + " " + driver["direction"] for driver in data["drivers"][:3])
        text += (
            f"\n\nFor **{data['brand']}**: DNA fit p{data['fit_percentile']} ({drivers}); "
            f"Huff captures {data['huff_captured']:,} with {int(data['cannibalisation_ratio'] * 100)}% cannibalised; "
            f"nearest own store {data['nearest_own_m']} m."
        )
    return text


def compare_sites(data: dict) -> str:
    sites = data["sites"]
    rows = ["| | " + " | ".join(f"Site {i}" for i in range(1, len(sites) + 1)) + " |", "|---" * (len(sites) + 1) + "|"]
    rows += [f"| {key.replace('_', ' ')} | " + " | ".join(str(site.get(key)) for site in sites) + " |" for key in COMPARISON_ROWS]
    overlaps = "; ".join(
        f"sites {item['a']}–{item['b']}: {item['distance_m']} m apart, {int(item['catchment_overlap'] * 100)}% catchment overlap"
        for item in data["overlaps"]
    )
    return "\n".join(rows) + (f"\n\n{overlaps}" if overlaps else "")


def simulate_opening(data: dict) -> str:
    if not data["impact"]:
        return data.get("note") or "No stores affected."
    lines = "\n".join(f"- {item['store']} ({item['distance_m']} m): {item['change_pct']}%" for item in data["impact"][:6])
    return (
        f"**What-if: a new {data['who']} opens there.** {data['brand']} stores within 1.5 km lose "
        f"{abs(data['total_change_pct'])}% of their modelled demand in total:\n\n{lines}"
    )


def lookalikes(data: dict) -> str:
    lines = "\n".join(
        f"{i}. {site['where']} ({site['colonia']}) – more alike than {int(site['similarity'] * 100)}% of the city"
        for i, site in enumerate(data["sites"], start=1)
    )
    return f"Places most like **{data['reference']}** (similarity = share of the city's commercial cells that are less alike):\n\n{lines}"


def run_sql(data: dict) -> str:
    rows = data["result"]
    if len(rows) != 1:
        return f"{data['rows']} rows."
    return ", ".join(_sql_value(key, value) for key, value in rows[0].items())


def make_chart(data: dict) -> str:
    return f"Chart ready ({data['rows']} rows)."


def list_brands(data: dict) -> str:
    return "Brands I can analyse: " + ", ".join(f"{brand} ({count})" for brand, count in data.items())


def raw_json(data) -> str:
    return "```\n" + json.dumps(data, indent=1, default=str)[:MAX_RAW_CHARS] + "\n```"


def _pick_row(pick: dict) -> str:
    net = pick["huff_captured"] - pick["huff_cannibalised"]
    cannibalised = int(pick["cannibalisation_ratio"] * 100)
    stays = int(pick["p_stays_top_k"] * 100)
    return (
        f"| {pick['rank']} | {pick['where']} | {pick['score']} · p{pick['dna_fit_percentile']} | "
        f"{net:,} ({cannibalised}% cannib.) | {stays}% · {pick['data_confidence']} |"
    )


def _why_first(picks: list[dict]) -> str:
    if not picks:
        return ""
    top = picks[0]
    strongest = sorted(top["points"].items(), key=lambda item: -item[1])[:3]
    factors = ", ".join(f"{label.split(' (')[0].lower()} {points} pts" for label, points in strongest)
    drivers = ", ".join(f"{driver['feature'].lower()} ({driver['direction']})" for driver in top["drivers"])
    return f"\n\n**Why #1:** {factors}; local drivers: {drivers}."


def _sql_value(key: str, value) -> str:
    if isinstance(value, (int, float)):
        return f"**{key.replace('_', ' ')}**: {value:,}"
    return f"**{key}**: {value}"


WRITERS = {
    "area_profile": area_profile,
    "rank_sites": rank_sites,
    "find_whitespace": find_whitespace,
    "brand_dna": brand_dna,
    "profile_site": profile_site,
    "compare_sites": compare_sites,
    "simulate_opening": simulate_opening,
    "lookalikes": lookalikes,
    "run_sql": run_sql,
    "make_chart": make_chart,
    "list_brands": list_brands,
}
