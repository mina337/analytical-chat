"""Downloads the infrastructure and hazard layers behind the warehouse and data-center use cases into
data/raw/dfw/infrastructure. All free and public, about 150 MB; files already downloaded are skipped.

    make fetch-dfw          (runs scripts/fetch_dfw.py, then this)

  overture_infrastructure.parquet  Overture Maps infrastructure (OpenStreetMap-derived, with the OSM tags): freeway exits,
                                   power lines and substations with voltage, power plants, airports
  overture_land_use.parquet        Overture Maps land use: industrial areas
  peeringdb.json         PeeringDB colocation facilities in Texas (data centers, internet exchange presence)
  intermodal.json        BTS NTAD rail intermodal (TOFC/COFC) terminals
  nri_tracts.json        FEMA National Risk Index by census tract (PASDA mirror; hazards.fema.gov refuses scripts)
  flood_zones.json       FEMA 1%-annual-chance flood zones (Esri Living Atlas copy of the NFHL, simplified to ~20 m)
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "dfw" / "infrastructure"
SOUTH, WEST, NORTH, EAST = 32.0, -98.15, 33.45, -95.8
STATE_FIPS = "48"
COUNTY_FIPS = ("085", "113", "121", "139", "231", "251", "257", "367", "397", "439", "497")
USER_AGENT = {"User-Agent": "atlas-site-selection/1.0 (public data download)"}
OVERTURE_TYPES = ("infrastructure", "land_use")
PEERINGDB_URL = "https://www.peeringdb.com/api/fac?state=TX"
INTERMODAL_URL = "https://services.arcgis.com/xOi1kZaI0eWDREZv/ArcGIS/rest/services/NTAD_Intermodal_Freight_Facilities_Rail_TOFC_COFC/FeatureServer/0/query"
NRI_URL = "https://mapservices.pasda.psu.edu/server/rest/services/pasda/FEMA_NationalRiskIndex/MapServer/0/query"
FLOOD_URL = "https://services.arcgis.com/P3ePLMYs2RVChkJx/ArcGIS/rest/services/USA_Flood_Hazard_Reduced_Set_gdb/FeatureServer/0/query"
NRI_HAZARDS = ("TRND", "HAIL", "RFLD", "HWAV", "SWND")
FLOOD_PAGE = 750
NRI_PAGE = 2000
FLOOD_SIMPLIFY_DEGREES = 0.0002
RETRIES = 3


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for kind in OVERTURE_TYPES:
        fetch_overture(kind, RAW_DIR / f"overture_{kind}.parquet")
    fetch_once(RAW_DIR / "peeringdb.json", peeringdb_facilities)
    fetch_once(RAW_DIR / "intermodal.json", intermodal_terminals)
    fetch_once(RAW_DIR / "nri_tracts.json", risk_index_tracts)
    fetch_once(RAW_DIR / "flood_zones.json", flood_zones)
    print(f"\nDone. Files are in {RAW_DIR}. Next: make data REGION=dfw")


def fetch_once(target: Path, download) -> None:
    if target.exists():
        print(f"have {target.name}")
        return
    print(f"downloading {target.name}…", flush=True)
    content = download()
    partial = target.with_suffix(".part")
    partial.write_text(json.dumps(content))
    partial.rename(target)
    print(f"saved {target.name} ({target.stat().st_size / 1e6:.1f} MB)")


def fetch_overture(kind: str, target: Path, box: tuple[float, float, float, float] = (SOUTH, WEST, NORTH, EAST)) -> None:
    """Overture Maps rather than the Overpass API: one static file per release, no busy public server in the way.
    box is (south, west, north, east)."""
    if target.exists():
        print(f"have {target.name}")
        return
    south, west, north, east = box
    print(f"downloading Overture {kind} for {south},{west} – {north},{east}…", flush=True)
    bbox = f"--bbox={west},{south},{east},{north}"
    subprocess.run([overture_downloader(), "download", bbox, "-f", "geoparquet", f"--type={kind}", "-o", str(target)], check=True)


def peeringdb_facilities() -> list[dict]:
    facilities = get_json(urllib.request.Request(PEERINGDB_URL, headers=USER_AGENT))["data"]
    return [facility for facility in facilities if _inside_box(facility.get("latitude"), facility.get("longitude"))]


def intermodal_terminals() -> list[dict]:
    return _arcgis_features(INTERMODAL_URL, {**_box_filter(), "outFields": "*"}, page=1000)


def risk_index_tracts() -> list[dict]:
    fields = ["TRACTFIPS", "NRI_VER", "RISK_SCORE", *[f"{hazard}_{kind}" for hazard in NRI_HAZARDS for kind in ("AFREQ", "RISKS")]]
    counties = ",".join(f"'{county}'" for county in COUNTY_FIPS)
    where = f"STATEFIPS='{STATE_FIPS}' AND COUNTYFIPS IN ({counties})"
    parameters = {"where": where, "outFields": ",".join(fields), "returnGeometry": "false"}
    return [feature["attributes"] for feature in _arcgis_features(NRI_URL, parameters, page=NRI_PAGE)]


def flood_zones() -> list[dict]:
    """Only the special flood hazard area (SFHA_TF = 'T': zones A, AE, AH, AO…), as polygon rings in lon/lat."""
    parameters = {
        **_box_filter(),
        "where": "SFHA_TF='T'",
        "outFields": "FLD_ZONE",
        "maxAllowableOffset": str(FLOOD_SIMPLIFY_DEGREES),
        "geometryPrecision": "5",
    }
    features = _arcgis_features(FLOOD_URL, parameters, page=FLOOD_PAGE)
    return [
        dict(zone=feature["attributes"]["FLD_ZONE"], rings=feature["geometry"]["rings"]) for feature in features if feature.get("geometry")
    ]


def overture_downloader() -> str:
    """The `overturemaps` command from this Python's environment, else from PATH."""
    beside_python = Path(sys.executable).parent / "overturemaps"
    found = str(beside_python) if beside_python.exists() else shutil.which("overturemaps")
    if found is None:
        sys.exit("The Overture downloader is missing: pip install overturemaps (or: uv pip install overturemaps)")
    return found


def _arcgis_features(url: str, parameters: dict, page: int) -> list[dict]:
    features, offset = [], 0
    while True:
        query = {"where": "1=1", **parameters, "outSR": "4326", "f": "json", "resultOffset": offset, "resultRecordCount": page}
        batch = get_json(urllib.request.Request(f"{url}?{urllib.parse.urlencode(query)}", headers=USER_AGENT))
        if "error" in batch:
            sys.exit(f"{url}: {batch['error']}")
        features.extend(batch.get("features", []))
        print(f"  {len(features)} features", flush=True)
        if not batch.get("exceededTransferLimit") and len(batch.get("features", [])) < page:
            return features
        offset += page


def _box_filter() -> dict:
    return {
        "geometry": f"{WEST},{SOUTH},{EAST},{NORTH}",
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
    }


def _inside_box(lat, lon) -> bool:
    return lat is not None and lon is not None and SOUTH <= lat <= NORTH and WEST <= lon <= EAST


def get_json(request: urllib.request.Request, timeout: float = 180):
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            if error.code < 500 or attempt == RETRIES - 1:
                raise
            time.sleep(10 * (attempt + 1))
        except (OSError, json.JSONDecodeError):
            if attempt == RETRIES - 1:
                raise
            time.sleep(10 * (attempt + 1))
    return None


if __name__ == "__main__":
    main()
