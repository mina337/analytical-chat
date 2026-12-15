"""Mexico City site grid: every hexagon of the 16 alcaldías, built from the same store as the retail model plus
Mexico City's public infrastructure and risk layers.

Sources: Censo 2020 blocks (households, employed residents), DENUE (freight and warehouse jobs, data centers),
Overture infrastructure and land use (freeway exits, substations, high-voltage lines, airport, rail yards, industrial
land), PeeringDB (colocation and exchange facilities) and the Atlas de Riesgos de la CDMX (geotechnical zones,
subsidence, street flooding 2016–2018, hail and electrical-storm days).
"""

from __future__ import annotations

import json
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely
from shapely.geometry import shape

from .build import INFRASTRUCTURE_DIR, h3_cells, most_frequent
from .build_sites import (
    DATA_CENTER_NAME,
    INFRASTRUCTURE_FILE,
    LAND_USE_FILE,
    POINT_CLASSES,
    POINT_COLUMNS,
    SITE_RESOLUTION,
    add_access,
    add_industrial_share,
    count_in_sites,
    covered_share,
    data_centers,
    drive_radius_km,
    exchanges,
    km,
    nearest,
    nearest_index,
    overture_points,
    read_json,
    read_overture_infrastructure,
    sum_within,
)
from .region import Region

# Mexico City traffic is far slower than the 50 km/h metro average used for Dallas–Fort Worth.
AVERAGE_SPEED_KMH = 25.0
FREIGHT_CODES = ("484", "492", "493")  # freight trucking, couriers and parcel delivery, warehousing
CLUSTER_RADIUS_KM = 5.0
FLOOD_RADIUS_KM = 1.0
FLOOD_YEARS = (2016, 2017, 2018)
SAME_YARD_KM = 1.5
EDGE_KM = 0.6
OUTSIDE_CITY = "Estado de México"
SPANISH_DATA_CENTER_NAME = r"(?i)\bcentro de datos\b"
RAIL_FREIGHT_NAME = r"(?i)ferrocarril|ferrovalle|pantaco|carga"
MAJOR_AIRPORTS = ("Aeropuerto Internacional de la Ciudad de México",)
OPEN_SPACE_CLASSES = ["park", "nature_reserve", "national_park", "golf_course", "cemetery", "university", "stadium", "military"]
FOREST_CLASSES = ["wood", "forest"]
GROUND_ZONES = {"Zona I": 1, "Zona II": 2, "Zona III": 3}  # lomas (firm rock), transición, lago (soft lakebed clay)
LAND_FILE = "overture_land.parquet"
GEOTECHNICAL_FILE = "atlas_geotechnical_zones.geojson"
SUBSIDENCE_FILE = "atlas_subsidence.geojson"
HAIL_FILE = "atlas_hail.geojson"
ELECTRICAL_STORM_FILE = "atlas_electrical_storms.geojson"
FLOODING_FILE = "atlas_flooding_{year}.geojson"


def build(raw: Path, out: Path, region: Region) -> None:
    infrastructure = raw / INFRASTRUCTURE_DIR
    zones = read_geotechnical_zones(infrastructure / GEOTECHNICAL_FILE, region)
    sites = site_grid(zones)
    print("site hexagons", len(sites))
    blocks = pd.read_parquet(out / "blocks.parquet", columns=["lat", "lon", "pobtot", "vivpar_hab", "pocupada"])
    businesses = pd.read_parquet(out / "businesses.parquet", columns=["name", "code", "workers", "lat", "lon"])
    micro = pd.read_parquet(out / "micro.parquet", columns=["h10", "lat", "lon", "colonia", "cp"])
    infrastructure_table = read_overture_infrastructure(infrastructure / INFRASTRUCTURE_FILE)
    points = infrastructure_points(infrastructure, infrastructure_table, businesses, region)
    add_places(sites, micro)
    add_people(sites, blocks)
    add_jobs(sites, businesses)
    add_access(sites, infrastructure_table, points)
    add_industrial_share(sites, infrastructure)
    add_open_space_share(sites, infrastructure)
    add_hazards(sites, infrastructure)
    add_existing_sites(sites, businesses, points)
    points["alcaldia"] = _alcaldia_of(points, sites)
    sites.to_parquet(out / "sites.parquet")
    points.to_parquet(out / "infrastructure.parquet")
    print("infrastructure points", points.kind.value_counts().to_dict())


def read_geotechnical_zones(path: Path, region: Region) -> pd.DataFrame:
    """The Atlas geotechnical map: it covers the whole valley; its polygons in the 16 alcaldías are the territory."""
    features = [item for item in _features(path) if item["properties"]["NOM_MUN"] in region.districts]
    return pd.DataFrame(
        {
            "alcaldia": [item["properties"]["NOM_MUN"] for item in features],
            "ground_zone": [GROUND_ZONES[item["properties"]["INTENSIDAD"]] for item in features],
            "geometry": [shape(item["geometry"]) for item in features],
        }
    )


def site_grid(zones: pd.DataFrame) -> pd.DataFrame:
    """Hexagons whose centre lies in Mexico City, with their alcaldía and geotechnical zone."""
    cells = sorted({cell for geometry in zones.geometry for cell in h3.geo_to_cells(geometry, SITE_RESOLUTION)})
    centres = np.array([h3.cell_to_latlng(cell) for cell in cells])
    sites = pd.DataFrame({"h8": cells, "lat": centres[:, 0], "lon": centres[:, 1]})
    containing = _containing_polygon(sites, zones.geometry)
    sites["alcaldia"] = zones.alcaldia.to_numpy()[containing]
    sites["ground_zone"] = zones.ground_zone.to_numpy()[containing]
    return sites


def infrastructure_points(folder: Path, table: pd.DataFrame, businesses: pd.DataFrame, region: Region) -> pd.DataFrame:
    """Named points: substations, power plants, freeway exits, the airport, data centers, exchange facilities and
    rail freight yards. kv is the highest voltage for power assets."""
    peeringdb = read_json(folder / "peeringdb.json")
    named = businesses[
        businesses.name.str.contains(DATA_CENTER_NAME, regex=True, na=False)
        | businesses.name.str.contains(SPANISH_DATA_CENTER_NAME, regex=True, na=False)
    ]
    frames = [
        overture_points(table[(table["class"].map(POINT_CLASSES) != "airport") | table.name.isin(MAJOR_AIRPORTS)]),
        data_centers(peeringdb, named),
        exchanges(peeringdb),
        rail_yards(folder / LAND_USE_FILE),
    ]
    points = pd.concat(frames, ignore_index=True)
    points = points[(points.kind != "airport") | ~points.duplicated(["kind", "name"])]
    inside = points.lat.between(*region.lat_range) & points.lon.between(*region.lon_range)
    return points[inside].reset_index(drop=True)


def rail_yards(path: Path) -> pd.DataFrame:
    """Freight rail yards (Pantaco, Ferrovalle, Tacuba, Xalostoc…): Mexico City's rail-to-truck transfer points."""
    land_use = pq.read_table(path, columns=["class", "names", "geometry"])
    railway = land_use.filter(pc.equal(land_use["class"], "railway")).to_pandas()
    names = railway.names.map(lambda names: (names or {}).get("primary") or "")
    freight = railway[names.str.contains(RAIL_FREIGHT_NAME, regex=True)]
    centres = shapely.centroid(shapely.from_wkb(freight.geometry.to_numpy()))
    yards = pd.DataFrame(
        {"kind": "intermodal", "name": names[freight.index].to_numpy(), "lat": shapely.get_y(centres), "lon": shapely.get_x(centres),
         "kv": 0.0, "operator": ""},
        columns=POINT_COLUMNS,
    )  # fmt: skip
    return _one_per_yard(yards)


def add_places(sites: pd.DataFrame, micro: pd.DataFrame) -> None:
    """Colonia and CP: the most common among the hexagon's micro-cells, else the nearest micro-cell's."""
    micro = micro.assign(h8=[h3.cell_to_parent(cell, SITE_RESOLUTION) for cell in micro.h10])
    by_site = micro.groupby("h8").agg(colonia=("colonia", most_frequent), cp=("cp", most_frequent))
    closest = nearest_index(sites, micro)
    for column in ("colonia", "cp"):
        own = sites.h8.map(by_site[column])
        sites[column] = own.where(own.notna() & (own != ""), micro[column].to_numpy()[closest])
    sites["area_km2"] = [h3.cell_area(cell, unit="km^2") for cell in sites.h8]


def add_people(sites: pd.DataFrame, blocks: pd.DataFrame) -> None:
    """Censo 2020: households a 20-minute drive away, and employed residents (the labour pool) within 30 minutes."""
    blocks = blocks.fillna({"pobtot": 0, "vivpar_hab": 0, "pocupada": 0}).assign(h8=h3_cells(blocks, SITE_RESOLUTION))
    totals = blocks.groupby("h8")[["pobtot", "vivpar_hab"]].sum()
    sites["residents"] = sites.h8.map(totals.pobtot).fillna(0).round()
    sites["households"] = sites.h8.map(totals.vivpar_hab).fillna(0).round()
    sites["residents_per_km2"] = (sites.residents / sites.area_km2).round(1)
    sites["households_20min"] = sum_within(sites, blocks, blocks.vivpar_hab.to_numpy(), _drive_km(20))
    sites["logistics_workers_30min"] = sum_within(sites, blocks, blocks.pocupada.to_numpy(), _drive_km(30))


def add_jobs(sites: pd.DataFrame, businesses: pd.DataFrame) -> None:
    """DENUE: all jobs, and jobs in freight trucking, couriers and warehousing (where warehouses already are)."""
    businesses = businesses.assign(h8=h3_cells(businesses, SITE_RESOLUTION))
    freight = businesses[businesses.code.astype(str).str.startswith(FREIGHT_CODES)]
    sites["jobs"] = sites.h8.map(businesses.groupby("h8").workers.sum()).fillna(0)
    sites["warehouse_jobs"] = sites.h8.map(freight.groupby("h8").workers.sum()).fillna(0)
    sites["warehouse_jobs_5km"] = sum_within(sites, freight, freight.workers.to_numpy(dtype=float), CLUSTER_RADIUS_KM)


def add_open_space_share(sites: pd.DataFrame, folder: Path) -> None:
    """Share of the hexagon that is forest, park, reserve, golf course, cemetery, campus, stadium or military land."""
    shapes = [*_shapes_of_class(folder / LAND_USE_FILE, OPEN_SPACE_CLASSES), *_shapes_of_class(folder / LAND_FILE, FOREST_CLASSES)]
    sites["open_space_share"] = covered_share(sites, shapes)


def add_hazards(sites: pd.DataFrame, folder: Path) -> None:
    """Atlas de Riesgos: street-flooding incidents a year within 1 km, hail plus electrical-storm days a year, and
    regional subsidence in cm a year. Ground zone (seismic amplification) comes with the grid."""
    incidents = pd.concat([_flood_incidents(folder / FLOODING_FILE.format(year=year)) for year in FLOOD_YEARS])
    sites["flood_frequency"] = sum_within(sites, incidents, np.ones(len(incidents)), FLOOD_RADIUS_KM) / len(FLOOD_YEARS)
    sites["flood_frequency"] = sites.flood_frequency.round(2)
    hail = _polygon_values(sites, folder / HAIL_FILE, lambda value: float(value))
    storms = _polygon_values(sites, folder / ELECTRICAL_STORM_FILE, lambda value: float(value))
    sites["storm_frequency"] = (hail + storms).round(1)
    sites["subsidence_cm_per_year"] = _polygon_values(sites, folder / SUBSIDENCE_FILE, _range_midpoint)


def add_existing_sites(sites: pd.DataFrame, businesses: pd.DataFrame, points: pd.DataFrame) -> None:
    """What is already there: freight and warehouse businesses (DENUE) and data centers, for the patterns and SQL."""
    freight = businesses[businesses.code.astype(str).str.startswith(FREIGHT_CODES)]
    sites["logistics_places"] = count_in_sites(sites, freight)
    sites["data_centers"] = count_in_sites(sites, points[points.kind == "data_center"])


def _alcaldia_of(points: pd.DataFrame, sites: pd.DataFrame) -> np.ndarray:
    """The alcaldía of the nearest hexagon; points beyond the city's edge are in the State of Mexico."""
    index, distance_km = nearest(points, sites)
    return np.where(distance_km <= EDGE_KM, sites.alcaldia.to_numpy()[index], OUTSIDE_CITY)


def _shapes_of_class(path: Path, classes: list[str]) -> np.ndarray:
    table = pq.read_table(path, columns=["class", "geometry"])
    wanted = pc.is_in(table["class"], value_set=pa.array(classes))
    return shapely.from_wkb(table.filter(wanted).column("geometry").to_numpy(zero_copy_only=False))


def _drive_km(minutes: float) -> float:
    return drive_radius_km(minutes, AVERAGE_SPEED_KMH)


def _features(path: Path) -> list[dict]:
    return json.loads(path.read_bytes())["features"]


def _containing_polygon(sites: pd.DataFrame, polygons) -> np.ndarray:
    """Index of the polygon holding each hexagon centre, else of the nearest polygon."""
    tree = shapely.STRtree(list(polygons))
    centres = shapely.points(sites.lon.to_numpy(), sites.lat.to_numpy())
    return tree.query_nearest(centres, all_matches=False)[1]


def _polygon_values(sites: pd.DataFrame, path: Path, parse) -> np.ndarray:
    """The highest value (MAGNI_NUM) of the polygons holding each hexagon centre; 0 outside them."""
    values = np.zeros(len(sites))
    for item in _features(path):
        inside = shapely.contains_xy(shape(item["geometry"]), sites.lon.to_numpy(), sites.lat.to_numpy())
        values = np.where(inside, np.maximum(values, parse(item["properties"]["MAGNI_NUM"])), values)
    return values


def _range_midpoint(text: str) -> float:
    low, high = (float(part) for part in str(text).split("-"))
    return (low + high) / 2


def _flood_incidents(path: Path) -> pd.DataFrame:
    coordinates = [item["geometry"]["coordinates"] for item in _features(path) if item.get("geometry")]
    return pd.DataFrame([(lat, lon) for lon, lat, *_ in coordinates], columns=["lat", "lon"])


def _one_per_yard(yards: pd.DataFrame) -> pd.DataFrame:
    """A yard is mapped as several zones (reception, sorting, dispatch): keep one point per yard."""
    keep, kept_positions = [], []
    for row in yards.itertuples():
        if all(km(row.lat, row.lon, lat, lon) > SAME_YARD_KM for lat, lon in kept_positions):
            keep.append(row.Index)
            kept_positions.append((row.lat, row.lon))
    return yards.loc[keep].reset_index(drop=True)
