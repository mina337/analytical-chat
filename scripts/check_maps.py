"""Live check of the configured maps API: one call per tool, with the same code path the agent uses.

python scripts/check_maps.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datachat.maps_api import provider_from
from datachat.settings import load_data_settings, load_maps_settings
from datachat.tools import DataTools, tools_for

ANTARA = dict(lat=19.4386, lon=-99.2029, label="Plaza Antara")
ZOCALO = dict(lat=19.4326, lon=-99.1332, label="Zócalo")


def main() -> None:
    maps_settings = load_maps_settings()
    provider = provider_from(maps_settings)
    if provider is None:
        raise SystemExit("No [maps] api_key in config.toml.")
    settings = load_data_settings()
    tools = tools_for(settings, maps=provider)
    print(f"provider: {provider.name}")
    for name, arguments, summary in _calls():
        result = tools.call(name, arguments).data
        status = "FAIL" if "error" in result else "ok  "
        print(f"{status} {name:13} {result['error'] if 'error' in result else summary(tools, result)}")


def _calls():
    shops = [dict(lat=19.4270, lon=-99.1677, label="Ángel de la Independencia"), dict(lat=19.4204, lon=-99.1819, label="Chapultepec")]
    return [
        ("geocode", dict(query="Plaza Antara Polanco, Ciudad de México"),
         lambda tools, result: _place(result["candidates"][0])),
        ("isochrone", dict(lat=ANTARA["lat"], lon=ANTARA["lon"], minutes=10, name="check_reach"), _isochrone_summary),
        ("directions", dict(stops=[ANTARA, ZOCALO], name="check_route"),
         lambda tools, result: f"{result['distance_km']} km, {result['duration_min']} min"),
        ("travel_times", dict(origins=[ANTARA], destinations=shops, name="check"),
         lambda tools, result: ", ".join(f"{row['destination']} {row['duration_min']} min" for row in result["nearest"])),
    ]  # fmt: skip


def _place(candidate: dict) -> str:
    return f"{candidate['name']} at {candidate['lat']:.4f}, {candidate['lon']:.4f}"


def _isochrone_summary(tools: DataTools, result: dict) -> str:
    cafes = tools.call("run_sql", {"sql": "select count(*) as n from businesses where coffee and in_zone('check_reach', lat, lon)"})
    return f"{result['area_km2']} km² reachable; {cafes.data['rows'][0]['n']} coffee shops inside"


if __name__ == "__main__":
    main()
