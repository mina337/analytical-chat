"""Builds the shared site grid: one row per H3 res-8 hexagon (about 0.74 km²) over the whole region, empty land
included, carrying every layer the non-retail use cases score on: households and logistics workers within a drive,
warehouse jobs, distance to freeway exits, rail intermodal terminals, high-voltage substations and lines, data centers
and internet exchanges, industrial land, FEMA flood zones and National Risk Index hazard frequencies.

Sources: Overture infrastructure and land use (OpenStreetMap-derived), PeeringDB, BTS NTAD, FEMA NFHL and NRI, LODES.
Runs after the region's own build when data/raw/<region>/infrastructure exists (scripts/fetch_dfw_infrastructure.py).
Writes sites.parquet (the grid) and infrastructure.parquet (the named points: substations, data centers, terminals…).
"""

from __future__ import annotations

import json
import re
import zipfile
from itertools import pairwise
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely
from shapely.geometry import Polygon
from sklearn.neighbors import BallTree

from .build import INFRASTRUCTURE_DIR, h3_cells, most_frequent
from .build_dfw import BLOCKS_ZIP, COUNTY_FIPS, RAC_PATTERN, WAC_PATTERN, read_dbf, read_lodes
from .geo import EARTH_RADIUS_M
from .region import Region

SITE_RESOLUTION = 8
COVERAGE_RESOLUTION = 10
CHILDREN_PER_SITE = 7 ** (COVERAGE_RESOLUTION - SITE_RESOLUTION)
# Straight-line radius of an N-minute drive: road distance is ~1.3x straight-line, average metro speed ~50 km/h.
ROAD_CIRCUITY = 1.3
AVERAGE_SPEED_KMH = 50.0
LOGISTICS_SECTORS = ["CNS05", "CNS06", "CNS08"]  # manufacturing, wholesale, transportation & warehousing
WAREHOUSE_SECTOR = "CNS08"
CLUSTER_RADIUS_KM = 5.0
ECOSYSTEM_RADIUS_KM = 15.0
HIGH_VOLTAGE_KV = 138.0
LINE_SAMPLE_KM = 0.2
SAME_FACILITY_KM = 0.3
MAX_KM_FROM_LAND_BLOCK = 1.2
REACH_CHUNK = 2000
LOGISTICS_PLACE_CODES = ("b2b_transportation_and_storage_service", "shipping_or_delivery_service", "wholesaler", "storage_facility")
DATA_CENTER_NAME = r"(?i)\bdata ?cent(?:er|re)s?\b"
STORM_HAZARDS = ("TRND", "HAIL", "SWND")
INFRASTRUCTURE_FILE = "overture_infrastructure.parquet"
LAND_USE_FILE = "overture_land_use.parquet"
POINT_CLASSES = {
    "substation": "substation", "plant": "power_plant", "motorway_junction": "interchange", "airport": "airport",
    "international_airport": "airport",
}  # fmt: skip
# Overture files airports under inconsistent classes; these are the region's passenger and air-cargo hubs.
MAJOR_AIRPORTS = ("Dallas/Fort Worth International Airport", "Dallas Love Field", "Fort Worth Alliance Airport")
POINT_COLUMNS = ["kind", "name", "lat", "lon", "kv", "operator"]


def build(raw: Path, out: Path, region: Region) -> None:
    infrastructure = raw / INFRASTRUCTURE_DIR
    land_blocks = read_land_blocks(raw / BLOCKS_ZIP, region)
    sites = site_grid(land_blocks)
    print("site hexagons", len(sites))
    blocks = pd.read_parquet(out / "blocks.parquet", columns=["geoid", "lat", "lon", "pobtot", "vivpar_hab"])
    businesses = pd.read_parquet(out / "businesses.parquet", columns=["name", "code", "lat", "lon"])
    micro = pd.read_parquet(out / "micro.parquet", columns=["h10", "lat", "lon", "city", "zip"])
    infrastructure_table = read_overture_infrastructure(infrastructure / INFRASTRUCTURE_FILE)
    points = infrastructure_points(infrastructure, infrastructure_table, businesses, region)
    add_places(sites, land_blocks, micro)
    add_people(sites, blocks)
    add_jobs(sites, raw, land_blocks)
    add_access(sites, infrastructure_table, points)
    add_land(sites, infrastructure)
    add_hazards(sites, infrastructure, land_blocks)
    add_existing_sites(sites, businesses, points)
    points["county"] = sites.county.to_numpy()[_nearest_index(points, sites)]
    sites.drop(columns=["tract"]).to_parquet(out / "sites.parquet")
    points.to_parquet(out / "infrastructure.parquet")
    print("infrastructure points", points.kind.value_counts().to_dict())


def read_land_blocks(path: Path, region: Region) -> pd.DataFrame:
    """Every 2020 block of the region's counties with some land, populated or not: they cover the whole territory."""
    with zipfile.ZipFile(path) as archive:
        member = next(name for name in archive.namelist() if name.endswith(".dbf"))
        table = read_dbf(archive.read(member), ["GEOID20", "INTPTLAT20", "INTPTLON20", "ALAND20"])
    blocks = pd.DataFrame(
        {
            "geoid": table.GEOID20.str.strip(),
            "lat": pd.to_numeric(table.INTPTLAT20, errors="coerce"),
            "lon": pd.to_numeric(table.INTPTLON20, errors="coerce"),
            "land_m2": pd.to_numeric(table.ALAND20, errors="coerce").fillna(0),
        }
    )
    blocks["county"] = blocks.geoid.str[2:5].map(COUNTY_FIPS)
    inside = blocks.county.notna() & (blocks.land_m2 > 0) & blocks.lat.between(*region.lat_range) & blocks.lon.between(*region.lon_range)
    return blocks[inside].reset_index(drop=True)


def site_grid(land_blocks: pd.DataFrame) -> pd.DataFrame:
    """Hexagons holding a land block, plus their neighbours (large rural blocks leave gaps), minus open water."""
    occupied = set(h3_cells(land_blocks, SITE_RESOLUTION))
    cells = sorted({neighbour for cell in occupied for neighbour in h3.grid_disk(cell, 1)})
    centres = np.array([h3.cell_to_latlng(cell) for cell in cells])
    sites = pd.DataFrame({"h8": cells, "lat": centres[:, 0], "lon": centres[:, 1]})
    index, distance_km = _nearest(sites, land_blocks)
    sites["county"] = land_blocks.county.to_numpy()[index]
    sites["tract"] = land_blocks.geoid.str[:11].to_numpy()[index]
    return sites[distance_km <= MAX_KM_FROM_LAND_BLOCK].reset_index(drop=True)


def read_overture_infrastructure(path: Path) -> pd.DataFrame:
    """The Overture infrastructure features the use cases need, with their OSM tags (voltage, operator, exit number)."""
    table = pq.read_table(path, columns=["class", "names", "source_tags", "geometry"])
    wanted = pc.is_in(table["class"], value_set=pa.array([*POINT_CLASSES, "power_line"]))
    frame = table.filter(wanted).to_pandas()
    tags = frame.source_tags.map(lambda pairs: dict(pairs) if pairs is not None else {})
    primary_names = frame.names.map(lambda names: (names or {}).get("primary") or "")
    return pd.DataFrame(
        {
            "class": frame["class"],
            "name": [_landmark_name(name, kind, tag) for name, kind, tag in zip(primary_names, frame["class"], tags)],
            "kv": tags.map(lambda tag: _kilovolts(tag.get("voltage"))),
            "operator": tags.map(lambda tag: tag.get("operator", "")),
            "geometry": shapely.from_wkb(frame.geometry.to_numpy()),
        }
    )


def infrastructure_points(folder: Path, table: pd.DataFrame, businesses: pd.DataFrame, region: Region) -> pd.DataFrame:
    """Named points: substations, power plants, freeway exits, major airports, data centers, exchange facilities and
    rail intermodal terminals. kv is the highest voltage for power assets."""
    peeringdb = _json(folder / "peeringdb.json")
    frames = [
        _overture_points(table[(table["class"].map(POINT_CLASSES) != "airport") | table.name.isin(MAJOR_AIRPORTS)]),
        _data_centers(peeringdb, businesses),
        _exchanges(peeringdb),
        _intermodal(_json(folder / "intermodal.json")),
    ]
    points = pd.concat(frames, ignore_index=True)
    inside = points.lat.between(*region.lat_range) & points.lon.between(*region.lon_range)
    return points[inside].reset_index(drop=True)


def add_places(sites: pd.DataFrame, land_blocks: pd.DataFrame, micro: pd.DataFrame) -> None:
    """City and ZIP: the most common among the hexagon's micro-cells, else the nearest micro-cell's."""
    micro = micro.assign(h8=[h3.cell_to_parent(cell, SITE_RESOLUTION) for cell in micro.h10])
    by_site = micro.groupby("h8").agg(city=("city", most_frequent), zip=("zip", most_frequent))
    nearest = _nearest_index(sites, micro)
    for column in ("city", "zip"):
        own = sites.h8.map(by_site[column])
        sites[column] = own.where(own.notna() & (own != ""), micro[column].to_numpy()[nearest])
    sites["area_km2"] = [h3.cell_area(cell, unit="km^2") for cell in sites.h8]


def add_people(sites: pd.DataFrame, blocks: pd.DataFrame) -> None:
    blocks = blocks.assign(h8=h3_cells(blocks, SITE_RESOLUTION))
    totals = blocks.groupby("h8")[["pobtot", "vivpar_hab"]].sum()
    sites["residents"] = sites.h8.map(totals.pobtot).fillna(0).round()
    sites["households"] = sites.h8.map(totals.vivpar_hab).fillna(0).round()
    sites["residents_per_km2"] = (sites.residents / sites.area_km2).round(1)
    sites["households_20min"] = _sum_within(sites, blocks, blocks.vivpar_hab.to_numpy(), drive_radius_km(20))


def add_jobs(sites: pd.DataFrame, raw: Path, land_blocks: pd.DataFrame) -> None:
    """LODES: jobs by work block (where warehouses are) and workers by home block (who could staff them)."""
    located = land_blocks.set_index("geoid")[["lat", "lon"]]
    work = located.join(read_lodes(raw, WAC_PATTERN, "w_geocode")[["C000", WAREHOUSE_SECTOR]], how="inner")
    home = located.join(read_lodes(raw, RAC_PATTERN, "h_geocode")[LOGISTICS_SECTORS], how="inner")
    work = work.assign(h8=h3_cells(work, SITE_RESOLUTION))
    by_site = work.groupby("h8")[["C000", WAREHOUSE_SECTOR]].sum()
    sites["jobs"] = sites.h8.map(by_site.C000).fillna(0)
    sites["warehouse_jobs"] = sites.h8.map(by_site[WAREHOUSE_SECTOR]).fillna(0)
    sites["warehouse_jobs_5km"] = _sum_within(sites, work, work[WAREHOUSE_SECTOR].to_numpy(), CLUSTER_RADIUS_KM)
    workers = home[LOGISTICS_SECTORS].sum(axis=1).to_numpy()
    sites["logistics_workers_30min"] = _sum_within(sites, home, workers, drive_radius_km(30))


def add_access(sites: pd.DataFrame, table: pd.DataFrame, points: pd.DataFrame) -> None:
    lines = table[(table["class"] == "power_line") & (table.kv >= HIGH_VOLTAGE_KV)]
    substations = points[(points.kind == "substation") & (points.kv >= HIGH_VOLTAGE_KV)]
    data_centers = points[points.kind == "data_center"]
    sites["km_to_interchange"] = _km_to_nearest(sites, points[points.kind == "interchange"])
    sites["km_to_intermodal"] = _km_to_nearest(sites, points[points.kind == "intermodal"])
    sites["km_to_airport"] = _km_to_nearest(sites, points[points.kind == "airport"])
    sites["km_to_substation"] = _km_to_nearest(sites, substations)
    sites["km_to_transmission"] = _km_to_nearest(sites, _vertices(lines.geometry))
    sites["km_to_data_center"] = _km_to_nearest(sites, data_centers)
    sites["km_to_exchange"] = _km_to_nearest(sites, points[points.kind == "exchange"])
    sites["data_centers_15km"] = _sum_within(sites, data_centers, np.ones(len(data_centers)), ECOSYSTEM_RADIUS_KM)


def add_land(sites: pd.DataFrame, folder: Path) -> None:
    land_use = pq.read_table(folder / LAND_USE_FILE, columns=["class", "geometry"])
    industrial = land_use.filter(pc.equal(land_use["class"], "industrial")).column("geometry").to_numpy(zero_copy_only=False)
    sites["industrial_share"] = _covered_share(sites, shapely.from_wkb(industrial))
    flood = [_flood_polygon(zone["rings"]) for zone in _json(folder / "flood_zones.json")]
    sites["flood_share"] = _covered_share(sites, flood)


def add_hazards(sites: pd.DataFrame, folder: Path, land_blocks: pd.DataFrame) -> None:
    """FEMA NRI annualized frequencies (events per year) of the hexagon's census tract."""
    tracts = pd.DataFrame(_json(folder / "nri_tracts.json")).set_index("TRACTFIPS")
    hazard = tracts.reindex(sites.tract)
    sites["flood_frequency"] = hazard.RFLD_AFREQ.to_numpy()
    sites["storm_frequency"] = hazard[[f"{name}_AFREQ" for name in STORM_HAZARDS]].sum(axis=1, min_count=1).to_numpy()
    sites["heat_frequency"] = hazard.HWAV_AFREQ.to_numpy()
    sites["nri_risk_score"] = hazard.RISK_SCORE.to_numpy()
    for column in ("flood_frequency", "storm_frequency", "heat_frequency", "nri_risk_score"):
        sites[column] = sites[column].fillna(sites[column].median())


def add_existing_sites(sites: pd.DataFrame, businesses: pd.DataFrame, points: pd.DataFrame) -> None:
    """What is already there: logistics businesses (Overture) and data centers, for the learned patterns and SQL."""
    logistics = businesses[businesses.code.astype(str).isin(LOGISTICS_PLACE_CODES)]
    sites["logistics_places"] = sites.h8.map(pd.Series(h3_cells(logistics, SITE_RESOLUTION)).value_counts()).fillna(0)
    data_centers = points[points.kind == "data_center"]
    sites["data_centers"] = sites.h8.map(pd.Series(h3_cells(data_centers, SITE_RESOLUTION)).value_counts()).fillna(0)


def drive_radius_km(minutes: float) -> float:
    return minutes / 60 * AVERAGE_SPEED_KMH / ROAD_CIRCUITY


def _overture_points(table: pd.DataFrame) -> pd.DataFrame:
    centres = shapely.centroid(table.geometry.to_numpy())
    return pd.DataFrame(
        {
            "kind": table["class"].map(POINT_CLASSES).to_numpy(),
            "name": table.name.to_numpy(),
            "lat": shapely.get_y(centres),
            "lon": shapely.get_x(centres),
            "kv": table.kv.to_numpy(),
            "operator": table.operator.to_numpy(),
        }
    ).dropna(subset=["kind"])


def _landmark_name(name: str, kind: str, tags: dict) -> str:
    """Unnamed exits are known by their exit number, unnamed substations by their operator."""
    if name:
        return name
    if kind == "motorway_junction" and tags.get("ref"):
        return f"Exit {tags['ref']}"
    if kind == "substation" and tags.get("operator"):
        return f"{tags['operator']} substation"
    return ""


def _data_centers(peeringdb: list[dict], businesses: pd.DataFrame) -> pd.DataFrame:
    """PeeringDB colocation facilities, plus Overture places named as data centers that are not already one of them."""
    colocation = pd.DataFrame(
        [
            dict(
                kind="data_center",
                name=item["name"],
                lat=item["latitude"],
                lon=item["longitude"],
                kv=0.0,
                operator=item.get("org_name") or "",
            )
            for item in peeringdb
        ],
        columns=POINT_COLUMNS,
    )
    named = businesses[businesses.name.str.contains(DATA_CENTER_NAME, regex=True, na=False)]
    places = pd.DataFrame({"kind": "data_center", "name": named.name, "lat": named.lat, "lon": named.lon, "kv": 0.0, "operator": ""})
    if len(colocation) and len(places):
        places = places[_km_to_nearest(places, colocation) > SAME_FACILITY_KM]
    return _deduplicated(pd.concat([colocation, places], ignore_index=True))


def _exchanges(peeringdb: list[dict]) -> pd.DataFrame:
    rows = [
        dict(kind="exchange", name=item["name"], lat=item["latitude"], lon=item["longitude"], kv=0.0, operator=item.get("org_name") or "")
        for item in peeringdb
        if item.get("ix_count")
    ]
    return pd.DataFrame(rows, columns=POINT_COLUMNS)


def _intermodal(terminals: list[dict]) -> pd.DataFrame:
    rows = [
        dict(kind="intermodal", name=item["attributes"]["TERMINAL"], lat=item["geometry"]["y"], lon=item["geometry"]["x"], kv=0.0,
             operator=item["attributes"].get("RAIL_CO") or "")
        for item in terminals
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=POINT_COLUMNS)


def _deduplicated(points: pd.DataFrame) -> pd.DataFrame:
    keep, kept_positions = [], []
    for row in points.itertuples():
        if all(_km(row.lat, row.lon, lat, lon) > SAME_FACILITY_KM / 3 for lat, lon in kept_positions):
            keep.append(row.Index)
            kept_positions.append((row.lat, row.lon))
    return points.loc[keep].reset_index(drop=True)


def _covered_share(sites: pd.DataFrame, shapes) -> np.ndarray:
    """Share of each hexagon's res-10 children whose centre falls inside any of the shapes."""
    covered: set[str] = set()
    for shape in shapes:
        if shape is None or shape.is_empty or shape.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        try:
            covered.update(h3.geo_to_cells(shape, COVERAGE_RESOLUTION))
        except (ValueError, h3.H3BaseException):
            continue
    parents = pd.Series([h3.cell_to_parent(cell, SITE_RESOLUTION) for cell in covered], dtype=str).value_counts()
    return (sites.h8.map(parents).fillna(0) / CHILDREN_PER_SITE).clip(upper=1).round(3).to_numpy()


def _flood_polygon(rings: list[list]) -> Polygon | None:
    """Esri rings in lon/lat: the largest is the outline; rings wound the other way are holes."""
    shells = [Polygon(ring) for ring in rings if len(ring) >= 4]
    if not shells:
        return None
    outline = max(shells, key=lambda shape: shape.area)
    clockwise = outline.exterior.is_ccw
    holes = [shape.exterior.coords for shape in shells if shape is not outline and shape.exterior.is_ccw != clockwise]
    return Polygon(outline.exterior.coords, holes)


def _vertices(lines) -> pd.DataFrame:
    """Points every ~200 m along the lines, so distance to the nearest point is distance to the line."""
    points = []
    for line in lines:
        if line is None or line.is_empty:
            continue
        coordinates = np.asarray(shapely.get_coordinates(line))
        for (start_lon, start_lat), (end_lon, end_lat) in pairwise(coordinates):
            steps = max(1, int(_km(start_lat, start_lon, end_lat, end_lon) / LINE_SAMPLE_KM))
            for fraction in np.arange(steps) / steps:
                points.append((start_lat + (end_lat - start_lat) * fraction, start_lon + (end_lon - start_lon) * fraction))
        if len(coordinates):
            points.append((coordinates[-1][1], coordinates[-1][0]))
    return pd.DataFrame(points, columns=["lat", "lon"])


def _km_to_nearest(points: pd.DataFrame, targets: pd.DataFrame) -> np.ndarray:
    if not len(targets):
        return np.full(len(points), np.nan)
    return np.round(_nearest(points, targets)[1], 2)


def _nearest_index(points: pd.DataFrame, targets: pd.DataFrame) -> np.ndarray:
    return _nearest(points, targets)[0]


def _nearest(points: pd.DataFrame, targets: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    tree = BallTree(np.radians(targets[["lat", "lon"]].to_numpy(dtype=float)), metric="haversine")
    distance, index = tree.query(np.radians(points[["lat", "lon"]].to_numpy(dtype=float)), k=1)
    return index[:, 0], distance[:, 0] * EARTH_RADIUS_M / 1000


def _sum_within(sites: pd.DataFrame, sources: pd.DataFrame, weights: np.ndarray, radius_km: float) -> np.ndarray:
    if not len(sources):
        return np.zeros(len(sites))
    tree = BallTree(np.radians(sources[["lat", "lon"]].to_numpy(dtype=float)), metric="haversine")
    centres = np.radians(sites[["lat", "lon"]].to_numpy(dtype=float))
    totals = np.zeros(len(sites))
    for start in range(0, len(sites), REACH_CHUNK):
        neighbours = tree.query_radius(centres[start : start + REACH_CHUNK], r=radius_km * 1000 / EARTH_RADIUS_M)
        totals[start : start + REACH_CHUNK] = [weights[found].sum() for found in neighbours]
    return np.round(totals)


def _km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    east = np.radians(lon2 - lon1) * np.cos(np.radians((lat1 + lat2) / 2))
    return float(EARTH_RADIUS_M * np.hypot(east, np.radians(lat2 - lat1)) / 1000)


def _kilovolts(voltage) -> float:
    """OSM voltage in volts, several circuits separated by ';' → the highest, in kV."""
    values = [float(value) for value in re.findall(r"\d+", str(voltage or ""))]
    return max(values) / 1000 if values else 0.0


def _json(path: Path):
    return json.loads(path.read_text())
