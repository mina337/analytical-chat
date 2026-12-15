from __future__ import annotations

from .features import CATCHMENT_RADIUS_M
from .ranking import DEFAULT_MIN_BRAND_M, DEFAULT_WHITESPACE_MIN_BRAND_M, FACTORS
from .region import Region
from .store import BUSINESS_COLUMNS, store_columns
from .usecases import use_cases

MICRO_COLUMNS = [
    "h10", "h9", "lat", "lon", "district", "neighbourhood", "postal_code", "units", "workers", "office_workers", "coffee",
    "pobtot", "vivpar_hab", "vph_autom", "vph_inter", "n_hotel", "n_culture",
]  # fmt: skip
SITE_COLUMNS = [
    "h8", "lat", "lon", "county", "city", "zip", "residents", "households", "residents_per_km2", "households_20min", "jobs",
    "warehouse_jobs", "warehouse_jobs_5km", "logistics_workers_30min", "km_to_interchange", "km_to_intermodal",
    "km_to_airport", "km_to_substation", "km_to_transmission", "km_to_data_center", "km_to_exchange", "data_centers_15km",
    "industrial_share", "flood_share", "flood_frequency", "storm_frequency", "heat_frequency", "nri_risk_score",
    "logistics_places", "data_centers",
]  # fmt: skip
INFRASTRUCTURE_KINDS = "substation, power_plant, data_center, exchange, intermodal, airport, interchange"
LATITUDE = {"type": "number"}
LONGITUDE = {"type": "number"}


def tool_specs(region: Region) -> list[dict]:
    """The tool schemas the LLM sees, worded for the region (area names, distances, data sources)."""
    area = {"type": "string", "description": region.area_hint}
    brand = {"type": "string", "description": region.brand_hint}
    specs = _specs(area, brand, region)
    if has_site_grid(region):
        specs += _use_case_specs(area)
    return specs


def has_site_grid(region: Region) -> bool:
    return (region.store_dir / "sites.parquet").exists()


def sql_tables(region: Region) -> str:
    businesses = ",".join(store_columns(BUSINESS_COLUMNS, region.areas))
    micro = ",".join(store_columns(MICRO_COLUMNS, region.areas))
    tables = f"businesses({businesses}); micro({micro},...); blocks(lat,lon,pobtot,vph_autom,vivpar_hab,...)"
    if has_site_grid(region):
        tables += (
            f"; sites({','.join(SITE_COLUMNS)}) = one row per H3 res-8 hexagon (~0.74 km²) of the whole region"
            f"; infrastructure(kind,name,lat,lon,kv,operator,county) with kind in ({INFRASTRUCTURE_KINDS})"
        )
    return tables


def _metres(region: Region, calibrated: float) -> str:
    return f"{region.meters(calibrated):.0f}"


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "name": name,
        "description": description,
        "input_schema": {"type": "object", "properties": properties, "required": required},
    }


def _specs(area: dict, brand: dict, region: Region) -> list[dict]:
    catchment = _metres(region, CATCHMENT_RADIUS_M)
    gate, whitespace_gate = _metres(region, DEFAULT_MIN_BRAND_M), _metres(region, DEFAULT_WHITESPACE_MIN_BRAND_M)
    district = region.areas.district_label
    return [
        _tool(
            "area_profile",
            "Profile an area: businesses, density vs city, daytime workers, residents, schooling, car ownership, street vendors, "
            "new openings, transit, brands present, and what the area is *special* at (location quotients). "
            "Use first for 'tell me about X' or before recommending.",
            {"area": area},
            ["area"],
        ),
        _tool(
            "rank_sites",
            "Rank candidate sites in an area for a brand. Scores = weighted glass-box factors (brand DNA fit learned from all "
            "the brand's stores region-wide, Huff net demand capture after cannibalisation, footfall proxy, affluence, transit, "
            "anchors, low competition). Gates out sites too close to an existing brand store. Returns robustness (probability "
            "the site stays top-k when weights vary) and a data-confidence grade.",
            {
                "area": area,
                "brand": brand,
                "k": {"type": "integer", "default": 5},
                "min_brand_m": {
                    "type": "number",
                    "default": float(gate),
                    "description": "Gate: minimum metres from an existing store of the brand.",
                },
                "weights": {
                    "type": "object",
                    "description": "Optional factor weights (any scale): " + ", ".join(FACTORS),
                    "additionalProperties": {"type": "number"},
                },
            },
            ["area", "brand"],
        ),
        _tool(
            "find_whitespace",
            "Find white space: places whose catchment looks like where the brand already succeeds (learned DNA) "
            "but with no brand store within min_brand_m.",
            {
                "area": area,
                "brand": brand,
                "k": {"type": "integer", "default": 8},
                "min_brand_m": {"type": "number", "default": float(whitespace_gate)},
            },
            ["area", "brand"],
        ),
        _tool(
            "brand_dna",
            "Explain where a brand opens: learns from all its stores vs. the rest of the region, spatially cross-validated "
            f"(leave-one-{district}-out AUC), with the strongest positive/negative drivers and medians around its stores vs elsewhere.",
            {"brand": brand},
            ["brand"],
        ),
        _tool(
            "profile_site",
            f"Deep profile of one location ({catchment} m catchment): workers, residents, rivals, anchors, transit, schooling; "
            "with brand: DNA fit percentile + local drivers, Huff capture and cannibalisation, nearest own store.",
            {"lat": LATITUDE, "lon": LONGITUDE, "brand": brand},
            ["lat", "lon"],
        ),
        _tool(
            "compare_sites",
            "Compare 2-5 locations side by side for a brand, including catchment overlap between them "
            "(cannibalisation risk between candidates).",
            {
                "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}},
                "brand": brand,
            },
            ["points", "brand"],
        ),
        _tool(
            "simulate_opening",
            "What-if: a competitor (who='competitor') or the brand itself (who='brand') opens at lat/lon. "
            f"Returns the % demand change for each of the brand's stores within {region.meters(1500) / 1000:.1f} km (Huff model).",
            {
                "lat": LATITUDE,
                "lon": LONGITUDE,
                "brand": brand,
                "who": {"type": "string", "enum": ["competitor", "brand"], "default": "competitor"},
            },
            ["lat", "lon", "brand"],
        ),
        _tool(
            "lookalikes",
            "Find places in an area most similar to a reference site "
            "(default: the brand's most representative existing store region-wide).",
            {"brand": brand, "area": area, "ref_lat": LATITUDE, "ref_lon": LONGITUDE, "k": {"type": "integer", "default": 6}},
            ["brand", "area"],
        ),
        _tool(
            "run_sql",
            f"Read-only DuckDB SQL for any count/aggregate question. Tables: {sql_tables(region)}. "
            f"{region.areas.postal_code} is 5-digit zero-padded. Use ILIKE for names. Max 200 rows returned.",
            {"sql": {"type": "string"}},
            ["sql"],
        ),
        _tool(
            "make_chart",
            "Plot a chart from a SQL query. kind: bar|line|scatter|pie|histogram.",
            {
                "sql": {"type": "string"},
                "kind": {"type": "string", "enum": ["bar", "line", "scatter", "pie", "histogram"]},
                "x": {"type": "string"},
                "y": {"type": "string"},
                "color": {"type": "string"},
                "title": {"type": "string"},
            },
            ["sql", "kind", "x"],
        ),
        _tool("list_brands", f"List brands detectable in the data with their {region.short_name} store counts.", {}, []),
    ]


def _use_case_specs(area: dict) -> list[dict]:
    """Tools for the non-retail use cases, all on the shared site grid."""
    keys = list(use_cases())
    case = {"type": "string", "enum": keys, "description": "; ".join(f"{key}: {value.summary}" for key, value in use_cases().items())}
    criteria_keys = sorted({criterion.key for value in use_cases().values() for criterion in value.criteria})
    return [
        _tool(
            "rank_locations",
            "Rank sites for a non-retail use case (warehouse, distribution center, data center) in an area, on the region's "
            "site grid (H3 res-8 hexagons, empty land included). Score = weighted criteria, each scored against the whole region "
            "(households and labour within a drive, freeway exits, rail intermodal, ≥138 kV substations and lines, data-center "
            "ecosystem, industrial land, FEMA flood and storm frequency, a learned fit to where such sites already are). Hard gates "
            "remove flood-zone, dense or badly connected hexagons. Returns robustness (probability a pick stays top-k as weights vary).",
            {
                "use_case": case,
                "area": area,
                "k": {"type": "integer", "default": 5},
                "weights": {
                    "type": "object",
                    "description": "Optional criterion weights (any scale), keys from: " + ", ".join(criteria_keys),
                    "additionalProperties": {"type": "number"},
                },
            },
            ["use_case", "area"],
        ),
        _tool(
            "explain_location",
            "Explain one location for a use case: points per criterion, the facts behind them, which gates pass or fail, "
            "the learned market fit, how it ranks against the whole region and the nearest named substation, data center, "
            "freeway exit or intermodal terminal.",
            {"lat": LATITUDE, "lon": LONGITUDE, "use_case": case},
            ["lat", "lon", "use_case"],
        ),
        _tool(
            "compare_locations",
            "Compare 2-5 locations for a use case side by side: scores, points per criterion, failed gates, distances apart.",
            {
                "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}},
                "use_case": case,
            },
            ["points", "use_case"],
        ),
        _tool(
            "use_case_criteria",
            "What a use case is scored on: criteria and weights, gates, pick spacing, and the learned pattern of where such "
            "sites already are (spatially cross-validated AUC, what they have more and less of). Omit use_case to list use cases.",
            {"use_case": case},
            [],
        ),
    ]
