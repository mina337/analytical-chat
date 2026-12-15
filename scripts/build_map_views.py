"""Builds docs/demo/examples/datachat_map_views.html: the worked map examples on interactive tile maps, plus a
"coffee shops within reach of a mall" example that uses a travel-time isochrone when a maps API key is configured
and a straight-line radius otherwise (or always, with --straight-line).

    python scripts/build_map_views.py [--straight-line]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json

from datachat.basemap import basemap_from
from datachat.maps_api import provider_from
from datachat.render_html import gallery_html
from datachat.settings import load_data_settings, load_maps_settings
from datachat.tools import DataTools, tools_for

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "docs" / "demo" / "examples"
OUTPUT_FILE = EXAMPLES_DIR / "datachat_map_views.html"
SPEC_FILES = ["site_starbucks_whitespace_maps.json", "site_pharmacy_iztapalapa_maps.json", "site_oxxo_density_maps.json",
              "story_internet_schooling_maps.json"]  # fmt: skip
MALL = "PLAZA ANTARA POLANCO"
DRIVE_MINUTES = 10
FALLBACK_RADIUS_M = 2000
CHECK_CAFES = 10
INTRO = """<h1>Data Chat maps: interactive, on real map tiles</h1>
<p>Each example starts from the question a user asked; the dashboard below it is the agent's answer. Every map pans,
zooms with the scroll wheel and shows a popup on hover. Scores come with their formula worked through. The first example
calls a live maps API (isochrones) and checks it against drive times from a second one.</p>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--straight-line", action="store_true", help="use a radius for the mall example even with a maps key")
    straight_line = parser.parse_args().straight_line
    settings, maps_settings = load_data_settings(), load_maps_settings()
    maps = None if straight_line else provider_from(maps_settings)
    tools = tools_for(settings, maps=maps)
    dashboards = [_render(tools, json.loads((EXAMPLES_DIR / name).read_text())) for name in SPEC_FILES]
    dashboards.insert(0, _render(tools, _reach_spec(tools)))
    page = gallery_html("Data Chat map views", INTRO, dashboards, basemap=basemap_from(maps_settings, shared=True))
    OUTPUT_FILE.write_text(page)
    print(f"wrote {OUTPUT_FILE}")


def _reach_spec(tools: DataTools) -> dict:
    """Finds the mall in the data, then a live isochrone (or, with no maps key, a radius) and the dashboard for it."""
    mall = tools.call("run_sql", {"sql": f"select avg(lat) as lat, avg(lon) as lon from businesses where center_name = '{MALL}'"})
    lat, lon = mall.data["rows"][0]["lat"], mall.data["rows"][0]["lon"]
    if tools.maps:
        return _isochrone_spec(tools, lat, lon)
    _checked(tools.call("radius_zone", dict(lat=lat, lon=lon, radius_m=FALLBACK_RADIUS_M, name="antara_reach",
                                            label=f"{FALLBACK_RADIUS_M / 1000:g} km from Plaza Antara (straight line)")))  # fmt: skip
    question = f"Show me all coffee shops within {FALLBACK_RADIUS_M / 1000:g} km of Plaza Antara"
    return _cafes_spec(question, f"within {FALLBACK_RADIUS_M / 1000:g} km (straight line)", extra_rows=[])


def _isochrone_spec(tools: DataTools, lat: float, lon: float) -> dict:
    """Drive-time zone from the Isochrones API, cross-checked with Distance Matrix drive times to the farthest cafés inside it."""
    zone = _checked(tools.call("isochrone", dict(lat=lat, lon=lon, minutes=DRIVE_MINUTES, name="antara_reach",
                                                 label=f"{DRIVE_MINUTES} min drive from Plaza Antara")))  # fmt: skip
    farthest = tools.call("run_sql", {"sql": f"select name, lat, lon from businesses where coffee and in_zone('antara_reach', lat, lon) "
                                             f"order by dist_m({lat}, {lon}, lat, lon) desc limit {CHECK_CAFES}"}).data["rows"]  # fmt: skip
    destinations = [dict(lat=row["lat"], lon=row["lon"], label=row["name"].title()) for row in farthest]
    _checked(tools.call("travel_times", dict(origins=[dict(lat=lat, lon=lon, label="Plaza Antara")], destinations=destinations,
                                             name="antara_check")))  # fmt: skip
    print(f"isochrone: {zone['area_km2']} km²; drive-time check over the {len(destinations)} farthest cafés written to travel_antara_check")
    check_rows = [[
        dict(id="check_max", type="kpi", title="Longest drive among the farthest cafés", format="number",
             sql="select max(duration_min) from travel_antara_check",
             caption=f"minutes, Distance Matrix with current traffic; the zone promises ≤ {DRIVE_MINUTES}"),
        dict(id="check", type="table", width=2, title="Cross-check: drive times to the farthest cafés inside the zone",
             sql="select destination as cafe, duration_min as drive_min, distance_km from travel_antara_check order by duration_min desc"),
    ]]  # fmt: skip
    question = f"Show me all coffee shops within a {DRIVE_MINUTES} min drive of Plaza Antara Polanco"
    return _cafes_spec(question, f"within a {DRIVE_MINUTES}-minute drive", extra_rows=check_rows, area_km2=zone["area_km2"])


def _cafes_spec(question: str, reach: str, extra_rows: list, area_km2: float | None = None) -> dict:
    inside = "from businesses where coffee and in_zone('antara_reach', lat, lon)"
    source = "Google Maps Platform Isochrones API (traffic-aware)" if area_km2 else "straight-line radius"
    return dict(
        question=question,
        title="${/kpi/cafes|integer} coffee shops are " + reach + " of Plaza Antara; ${/kpi/chains|integer} of them are chains",
        subtitle=f"Zone: {source}{f', {area_km2:g} km²' if area_km2 else ''} · coffee shops from INEGI DENUE 05/2026",
        rows=[
            [
                dict(id="cafes", type="kpi", title="Coffee shops in reach", format="integer", sql=f"select count(*) {inside}"),
                dict(id="chains", type="kpi", title="Of which chains", format="integer",
                     sql=f"select count(*) {inside} and brand is not null"),
                dict(id="starbucks", type="kpi", title="Starbucks", format="integer",
                     sql=f"select count(*) {inside} and brand = 'Starbucks'"),
            ],
            [
                dict(id="map", type="map", title="Coffee shops in reach (zone shaded)", width=2, layers=["antara_reach"], label="name",
                     color="kind", sql=f"select lat, lon, name, coalesce(brand, 'Independent') as kind, colonia {inside}"),
                dict(id="by_colonia", type="chart", kind="hbar", title="Where they are", x="colonia", y="cafes",
                     sql=f"select colonia, count(*) as cafes {inside} group by 1 order by 2 desc, 1 limit 10"),
            ],
            *extra_rows,
            [dict(id="how", type="insight", tone="info", title="How the agent answered",
                  text="It found Plaza Antara in the business data, asked the maps API for the area reachable "
                       + reach + ", then counted coffee shops inside that area with SQL. Every number comes from the data, not the API.")],
        ],
    )  # fmt: skip


def _checked(result) -> dict:
    if isinstance(result.data, dict) and "error" in result.data:
        raise SystemExit(f"maps step failed: {result.data['error']}")
    return result.data


def _render(tools: DataTools, spec: dict) -> list[dict]:
    result = tools.call("render_dashboard", spec)
    if result.data.get("errors"):
        raise SystemExit(f"{spec['title'][:60]}: {result.data['errors']}")
    return result.dashboard


if __name__ == "__main__":
    main()
