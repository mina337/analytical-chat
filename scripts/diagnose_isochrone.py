"""One-off check of Google's isochrone size: the same 10 minutes from two places, with and without traffic, and on foot.
Prints each polygon's area and reach; nothing is saved. Delete once the isochrone question is settled."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datachat.maps_api import GOOGLE_ISOCHRONES_URL, HttpRequest, http_send
from datachat.settings import load_maps_settings
from datachat.zones import area_km2, geometry_bounds

MINUTES = 10
PLACES = {"Plaza Antara": (19.4386, -99.2029), "Ángel de la Independencia": (19.4270, -99.1677)}
VARIANTS = [("DRIVE", "TRAFFIC_AWARE"), ("DRIVE", "TRAFFIC_UNAWARE"), ("WALK", "TRAFFIC_UNAWARE")]
KM_PER_DEGREE = 111.32


def main() -> None:
    key = load_maps_settings().api_key
    for place, (lat, lon) in PLACES.items():
        for mode, routing in VARIANTS:
            print(f"{place:26} {mode:5} {routing:16} {_measure(key, lat, lon, mode, routing)}")


def _measure(key: str, lat: float, lon: float, mode: str, routing: str) -> str:
    body = dict(location=dict(latitude=lat, longitude=lon), travelMode=mode, travelDuration=f"{MINUTES * 60}s",
                travelDirection="FROM", routingPreference=routing, polygonFidelity="HIGH", enableSmoothing=False)  # fmt: skip
    headers = {"X-Goog-Api-Key": key, "X-Goog-FieldMask": "*", "Content-Type": "application/json"}
    try:
        geometry = http_send(HttpRequest(GOOGLE_ISOCHRONES_URL, body=body, headers=headers))["isochrone"]["geoJson"]
    except Exception as error:
        return f"error: {error}"
    west, south, east, north = geometry_bounds(geometry)
    reach = max(abs(east - lon), abs(west - lon)) * KM_PER_DEGREE * 0.94, max(abs(north - lat), abs(south - lat)) * KM_PER_DEGREE
    parts = len(geometry["coordinates"]) if geometry["type"] == "MultiPolygon" else 1
    return f"{area_km2(geometry):6.2f} km²  furthest {max(reach):.1f} km  {parts} part(s)"


if __name__ == "__main__":
    main()
