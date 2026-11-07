from __future__ import annotations

from .ranking import FACTORS

AREA_HINT = "Postal code (06000), colonia (Roma Norte, Polanco), alcaldía (Cuauhtémoc), 'CDMX', a landmark name, or 'lat,lon,radius_m'."
BRAND_HINT = (
    "Exact brand name as stored, e.g. Starbucks, Cielito Querido, Oxxo, 7-Eleven, Farmacias del Ahorro. Call list_brands if unsure."
)
SQL_TABLES = (
    "businesses(id,name,code,activity,category,brand,coffee,transit,workers,street,colonia,alcaldia,cp,center_type,"
    "center_name,unit_type,year,lat,lon,h9,h10); "
    "micro(h10,h9,lat,lon,alcaldia,colonia,cp,units,workers,office_workers,coffee,pobtot,vivpar_hab,vph_autom,vph_inter,"
    "n_hotel,n_culture,...); "
    "blocks(mun,nom_mun,ageb,mza,lat,lon,pobtot,graproes,vph_autom,vivpar_hab)"
)

AREA = {"type": "string", "description": AREA_HINT}
BRAND = {"type": "string", "description": BRAND_HINT}
LATITUDE = {"type": "number"}
LONGITUDE = {"type": "number"}


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "name": name,
        "description": description,
        "input_schema": {"type": "object", "properties": properties, "required": required},
    }


TOOL_SPECS = [
    _tool(
        "area_profile",
        "Profile an area: businesses, density vs city, daytime workers, residents, schooling, car ownership, street vendors, "
        "new openings, transit, brands present, and what the area is *special* at (location quotients). "
        "Use first for 'tell me about X' or before recommending.",
        {"area": AREA},
        ["area"],
    ),
    _tool(
        "rank_sites",
        "Rank candidate sites in an area for a brand. Scores = weighted glass-box factors (brand DNA fit learned from all "
        "the brand's stores city-wide, Huff net demand capture after cannibalisation, footfall proxy, affluence, transit, "
        "anchors, low competition). Gates out sites too close to an existing brand store. Returns robustness (probability "
        "the site stays top-k when weights vary) and a data-confidence grade.",
        {
            "area": AREA,
            "brand": BRAND,
            "k": {"type": "integer", "default": 5},
            "min_brand_m": {"type": "number", "default": 300, "description": "Gate: minimum metres from an existing store of the brand."},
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
        {"area": AREA, "brand": BRAND, "k": {"type": "integer", "default": 8}, "min_brand_m": {"type": "number", "default": 800}},
        ["area", "brand"],
    ),
    _tool(
        "brand_dna",
        "Explain where a brand opens: learns from all its DENUE stores vs. the rest of the city, spatially cross-validated "
        "(leave-one-alcaldía-out AUC), with the strongest positive/negative drivers and medians around its stores vs elsewhere.",
        {"brand": BRAND},
        ["brand"],
    ),
    _tool(
        "profile_site",
        "Deep profile of one location (400 m walk catchment): workers, residents, rivals, anchors, transit, schooling; "
        "with brand: DNA fit percentile + local drivers, Huff capture and cannibalisation, nearest own store.",
        {"lat": LATITUDE, "lon": LONGITUDE, "brand": BRAND},
        ["lat", "lon"],
    ),
    _tool(
        "compare_sites",
        "Compare 2-5 locations side by side for a brand, including catchment overlap between them "
        "(cannibalisation risk between candidates).",
        {
            "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}},
            "brand": BRAND,
        },
        ["points", "brand"],
    ),
    _tool(
        "simulate_opening",
        "What-if: a competitor (who='competitor') or the brand itself (who='brand') opens at lat/lon. "
        "Returns the % demand change for each of the brand's stores within 1.5 km (Huff model).",
        {
            "lat": LATITUDE,
            "lon": LONGITUDE,
            "brand": BRAND,
            "who": {"type": "string", "enum": ["competitor", "brand"], "default": "competitor"},
        },
        ["lat", "lon", "brand"],
    ),
    _tool(
        "lookalikes",
        "Find places in an area most similar to a reference site (default: the brand's most representative existing store city-wide).",
        {"brand": BRAND, "area": AREA, "ref_lat": LATITUDE, "ref_lon": LONGITUDE, "k": {"type": "integer", "default": 6}},
        ["brand", "area"],
    ),
    _tool(
        "run_sql",
        f"Read-only DuckDB SQL for any count/aggregate question. Tables: {SQL_TABLES}. "
        "cp is 5-digit zero-padded. Use ILIKE for names. Max 200 rows returned.",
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
    _tool("list_brands", "List brands detectable in the data with their CDMX store counts.", {}, []),
]
