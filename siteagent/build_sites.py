"""The shared site grid: one row per H3 res-8 hexagon (about 0.7–0.8 km²) over the whole region, carrying every layer
the non-retail use cases score on (people and workers within a drive, logistics jobs, distance to freeway exits, rail
terminals, high-voltage substations and lines, data centers and internet exchanges, industrial land, hazards).

Each region has its own builder (build_sites_<region>.py) for its own sources; the helpers here are shared. Runs after
the region's build when data/raw[/<region>]/infrastructure exists. Writes sites.parquet (the grid) and
infrastructure.parquet (named points: substations, data centers, terminals…).
"""

from __future__ import annotations

import importlib
import json
import re
from itertools import pairwise
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely
from sklearn.neighbors import BallTree

from .build import h3_cells
from .geo import EARTH_RADIUS_M
from .region import Region

SITE_RESOLUTION = 8
COVERAGE_RESOLUTION = 10
CHILDREN_PER_SITE = 7 ** (COVERAGE_RESOLUTION - SITE_RESOLUTION)
# Straight-line radius of an N-minute drive: road distance is ~1.3x straight-line, average metro speed ~50 km/h.
ROAD_CIRCUITY = 1.3
AVERAGE_SPEED_KMH = 50.0
ECOSYSTEM_RADIUS_KM = 15.0
HIGH_VOLTAGE_KV = 138.0
LINE_SAMPLE_KM = 0.2
SAME_FACILITY_KM = 0.3
REACH_CHUNK = 2000
DATA_CENTER_NAME = r"(?i)\bdata ?cent(?:er|re)s?\b"
INFRASTRUCTURE_FILE = "overture_infrastructure.parquet"
LAND_USE_FILE = "overture_land_use.parquet"
POINT_CLASSES = {
    "substation": "substation", "plant": "power_plant", "motorway_junction": "interchange", "airport": "airport",
    "international_airport": "airport",
}  # fmt: skip
POINT_COLUMNS = ["kind", "name", "lat", "lon", "kv", "operator"]


def build(raw: Path, out: Path, region: Region) -> None:
    """Runs the region's own site-grid builder (siteagent/build_sites_<region>.py)."""
    importlib.import_module(f"siteagent.build_sites_{region.key}").build(raw, out, region)


def drive_radius_km(minutes: float, speed_kmh: float = AVERAGE_SPEED_KMH) -> float:
    return minutes / 60 * speed_kmh / ROAD_CIRCUITY


def grid_around(points: pd.DataFrame) -> pd.DataFrame:
    """The hexagons holding any of the points, plus their neighbours (large blocks leave gaps)."""
    occupied = set(h3_cells(points, SITE_RESOLUTION))
    cells = sorted({neighbour for cell in occupied for neighbour in h3.grid_disk(cell, 1)})
    centres = np.array([h3.cell_to_latlng(cell) for cell in cells])
    return pd.DataFrame({"h8": cells, "lat": centres[:, 0], "lon": centres[:, 1]})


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
            "kv": tags.map(lambda tag: kilovolts(tag.get("voltage"))),
            "operator": tags.map(lambda tag: tag.get("operator", "")),
            "geometry": shapely.from_wkb(frame.geometry.to_numpy()),
        }
    )


def overture_points(table: pd.DataFrame) -> pd.DataFrame:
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


def data_centers(peeringdb: list[dict], named: pd.DataFrame) -> pd.DataFrame:
    """PeeringDB colocation facilities, plus businesses named or classed as data centers that are not one of them."""
    colocation = pd.DataFrame(
        [
            dict(kind="data_center", name=item["name"], lat=item["latitude"], lon=item["longitude"], kv=0.0,
                 operator=item.get("org_name") or "")
            for item in peeringdb
        ],
        columns=POINT_COLUMNS,
    )  # fmt: skip
    places = pd.DataFrame({"kind": "data_center", "name": named.name, "lat": named.lat, "lon": named.lon, "kv": 0.0, "operator": ""})
    if len(colocation) and len(places):
        places = places[km_to_nearest(places, colocation) > SAME_FACILITY_KM]
    return deduplicated(pd.concat([colocation, places], ignore_index=True))


def exchanges(peeringdb: list[dict]) -> pd.DataFrame:
    rows = [
        dict(kind="exchange", name=item["name"], lat=item["latitude"], lon=item["longitude"], kv=0.0, operator=item.get("org_name") or "")
        for item in peeringdb
        if item.get("ix_count")
    ]
    return pd.DataFrame(rows, columns=POINT_COLUMNS)


def add_access(sites: pd.DataFrame, table: pd.DataFrame, points: pd.DataFrame) -> None:
    lines = table[(table["class"] == "power_line") & (table.kv >= HIGH_VOLTAGE_KV)]
    substations = points[(points.kind == "substation") & (points.kv >= HIGH_VOLTAGE_KV)]
    centers = points[points.kind == "data_center"]
    sites["km_to_interchange"] = km_to_nearest(sites, points[points.kind == "interchange"])
    sites["km_to_intermodal"] = km_to_nearest(sites, points[points.kind == "intermodal"])
    sites["km_to_airport"] = km_to_nearest(sites, points[points.kind == "airport"])
    sites["km_to_substation"] = km_to_nearest(sites, substations)
    sites["km_to_transmission"] = km_to_nearest(sites, vertices(lines.geometry))
    sites["km_to_data_center"] = km_to_nearest(sites, centers)
    sites["km_to_exchange"] = km_to_nearest(sites, points[points.kind == "exchange"])
    sites["data_centers_15km"] = sum_within(sites, centers, np.ones(len(centers)), ECOSYSTEM_RADIUS_KM)


def add_industrial_share(sites: pd.DataFrame, folder: Path) -> None:
    land_use = pq.read_table(folder / LAND_USE_FILE, columns=["class", "geometry"])
    industrial = land_use.filter(pc.equal(land_use["class"], "industrial")).column("geometry").to_numpy(zero_copy_only=False)
    sites["industrial_share"] = covered_share(sites, shapely.from_wkb(industrial))


def count_in_sites(sites: pd.DataFrame, points: pd.DataFrame) -> np.ndarray:
    return sites.h8.map(pd.Series(h3_cells(points, SITE_RESOLUTION)).value_counts()).fillna(0).to_numpy()


def deduplicated(points: pd.DataFrame) -> pd.DataFrame:
    keep, kept_positions = [], []
    for row in points.itertuples():
        if all(km(row.lat, row.lon, lat, lon) > SAME_FACILITY_KM / 3 for lat, lon in kept_positions):
            keep.append(row.Index)
            kept_positions.append((row.lat, row.lon))
    return points.loc[keep].reset_index(drop=True)


def covered_share(sites: pd.DataFrame, shapes) -> np.ndarray:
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


def vertices(lines) -> pd.DataFrame:
    """Points every ~200 m along the lines, so distance to the nearest point is distance to the line."""
    points = []
    for line in lines:
        if line is None or line.is_empty:
            continue
        coordinates = np.asarray(shapely.get_coordinates(line))
        for (start_lon, start_lat), (end_lon, end_lat) in pairwise(coordinates):
            steps = max(1, int(km(start_lat, start_lon, end_lat, end_lon) / LINE_SAMPLE_KM))
            for fraction in np.arange(steps) / steps:
                points.append((start_lat + (end_lat - start_lat) * fraction, start_lon + (end_lon - start_lon) * fraction))
        if len(coordinates):
            points.append((coordinates[-1][1], coordinates[-1][0]))
    return pd.DataFrame(points, columns=["lat", "lon"])


def km_to_nearest(points: pd.DataFrame, targets: pd.DataFrame) -> np.ndarray:
    if not len(targets):
        return np.full(len(points), np.nan)
    return np.round(nearest(points, targets)[1], 2)


def nearest_index(points: pd.DataFrame, targets: pd.DataFrame) -> np.ndarray:
    return nearest(points, targets)[0]


def nearest(points: pd.DataFrame, targets: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    tree = BallTree(np.radians(targets[["lat", "lon"]].to_numpy(dtype=float)), metric="haversine")
    distance, index = tree.query(np.radians(points[["lat", "lon"]].to_numpy(dtype=float)), k=1)
    return index[:, 0], distance[:, 0] * EARTH_RADIUS_M / 1000


def sum_within(sites: pd.DataFrame, sources: pd.DataFrame, weights: np.ndarray, radius_km: float) -> np.ndarray:
    if not len(sources):
        return np.zeros(len(sites))
    tree = BallTree(np.radians(sources[["lat", "lon"]].to_numpy(dtype=float)), metric="haversine")
    centres = np.radians(sites[["lat", "lon"]].to_numpy(dtype=float))
    totals = np.zeros(len(sites))
    for start in range(0, len(sites), REACH_CHUNK):
        neighbours = tree.query_radius(centres[start : start + REACH_CHUNK], r=radius_km * 1000 / EARTH_RADIUS_M)
        totals[start : start + REACH_CHUNK] = [weights[found].sum() for found in neighbours]
    return np.round(totals)


def km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    east = np.radians(lon2 - lon1) * np.cos(np.radians((lat1 + lat2) / 2))
    return float(EARTH_RADIUS_M * np.hypot(east, np.radians(lat2 - lat1)) / 1000)


def kilovolts(voltage) -> float:
    """OSM voltage in volts, several circuits separated by ';' → the highest, in kV."""
    values = [float(value) for value in re.findall(r"\d+", str(voltage or ""))]
    return max(values) / 1000 if values else 0.0


def read_json(path: Path):
    return json.loads(path.read_text())


def _landmark_name(name: str, kind: str, tags: dict) -> str:
    """Unnamed exits are known by their exit number, unnamed substations by their operator."""
    if name:
        return name
    if kind == "motorway_junction" and tags.get("ref"):
        return f"Exit {tags['ref']}"
    if kind == "substation" and tags.get("operator"):
        return f"{tags['operator']} substation"
    return ""
