"""Downloads the layers behind Mexico City's warehouse and data-center use cases into data/raw/infrastructure. All free
and public, about 150 MB; files already downloaded are skipped.

    make fetch-cdmx-sites

  overture_infrastructure.parquet  Overture Maps infrastructure (OpenStreetMap-derived, with the OSM tags): freeway exits,
                                   power lines and substations with voltage, power plants, airports
  overture_land_use.parquet        Overture Maps land use: industrial areas, rail yards, parks, campuses
  overture_land.parquet            Overture Maps land cover: forests and woods (Bosque de Chapultepec, the southern hills)
  peeringdb.json                   PeeringDB colocation facilities in the Mexico City box (data centers, exchanges)
  atlas_*.geojson                  Atlas de Riesgos de la Ciudad de México (SGIRPC) open data: geotechnical zones
                                   (hills / transition / lakebed), flooding spots 2016–2018, hail, electrical storms,
                                   ground subsidence
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_dfw_infrastructure import USER_AGENT, fetch_once, fetch_overture, get_json

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "infrastructure"
BOX = (19.0, -99.4, 19.65, -98.9)  # south, west, north, east: the Mexico City region box
OVERTURE_TYPES = ("infrastructure", "land_use", "land")
PEERINGDB_URL = "https://www.peeringdb.com/api/fac?country=MX"
ATLAS_URL = "https://www.atlas.cdmx.gob.mx/datosAbiertos/{name}.geojson"
ATLAS_LAYERS = {
    "atlas_geotechnical_zones": "SPC_Zonificacion_Geotecnica",
    "atlas_flooding_2016": "SPC_Encharcamientos_2016",
    "atlas_flooding_2017": "SPC_Encharcamientos_2017",
    "atlas_flooding_2018": "SPC_Encharcamientos_2018",
    "atlas_hail": "SPC_Pol_Granizo_Anual",
    "atlas_electrical_storms": "SPC_Pol_Tormentas_Electricas",
    "atlas_subsidence": "SPC_Hundimientos_ITRF",
}


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for kind in OVERTURE_TYPES:
        fetch_overture(kind, RAW_DIR / f"overture_{kind}.parquet", BOX)
    fetch_once(RAW_DIR / "peeringdb.json", peeringdb_facilities)
    for target, name in ATLAS_LAYERS.items():
        fetch_once(RAW_DIR / f"{target}.geojson", lambda name=name: atlas_layer(name))
    print(f"\nDone. Files are in {RAW_DIR}. Next: python -m siteagent.build --region cdmx --sites-only")


def peeringdb_facilities() -> list[dict]:
    south, west, north, east = BOX
    facilities = get_json(urllib.request.Request(PEERINGDB_URL, headers=USER_AGENT))["data"]
    return [
        facility
        for facility in facilities
        if facility.get("latitude") is not None and south <= facility["latitude"] <= north and west <= facility["longitude"] <= east
    ]


def atlas_layer(name: str) -> dict:
    return get_json(urllib.request.Request(ATLAS_URL.format(name=name), headers=USER_AGENT), timeout=600)


if __name__ == "__main__":
    main()
