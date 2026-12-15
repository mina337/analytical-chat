"""Dallas–Fort Worth site grid: every hexagon with land in the 11 counties, scored layers from US public sources.

Sources: Census 2020 land blocks, LODES jobs and workers, Overture infrastructure and land use, PeeringDB,
BTS intermodal terminals, FEMA flood zones (NFHL) and National Risk Index hazard frequencies.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import h3
import pandas as pd
from shapely.geometry import Polygon

from .build import INFRASTRUCTURE_DIR, h3_cells, most_frequent
from .build_dfw import BLOCKS_ZIP, COUNTY_FIPS, RAC_PATTERN, WAC_PATTERN, read_dbf, read_lodes
from .build_sites import (
    DATA_CENTER_NAME,
    INFRASTRUCTURE_FILE,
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
    grid_around,
    nearest,
    nearest_index,
    overture_points,
    read_json,
    read_overture_infrastructure,
    sum_within,
)
from .region import Region

LOGISTICS_SECTORS = ["CNS05", "CNS06", "CNS08"]  # manufacturing, wholesale, transportation & warehousing
WAREHOUSE_SECTOR = "CNS08"
CLUSTER_RADIUS_KM = 5.0
MAX_KM_FROM_LAND_BLOCK = 1.2
LOGISTICS_PLACE_CODES = ("b2b_transportation_and_storage_service", "shipping_or_delivery_service", "wholesaler", "storage_facility")
STORM_HAZARDS = ("TRND", "HAIL", "SWND")
HAZARD_COLUMNS = ("flood_frequency", "storm_frequency", "heat_frequency", "nri_risk_score")
# Overture files airports under inconsistent classes; these are the region's passenger and air-cargo hubs.
MAJOR_AIRPORTS = ("Dallas/Fort Worth International Airport", "Dallas Love Field", "Fort Worth Alliance Airport")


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
    add_places(sites, micro)
    add_people(sites, blocks)
    add_jobs(sites, raw, land_blocks)
    add_access(sites, infrastructure_table, points)
    add_industrial_share(sites, infrastructure)
    add_flood_zones(sites, infrastructure)
    add_hazards(sites, infrastructure)
    add_existing_sites(sites, businesses, points)
    points["county"] = sites.county.to_numpy()[nearest_index(points, sites)]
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
    """Hexagons around the land blocks, minus open water (no block within 1.2 km)."""
    sites = grid_around(land_blocks)
    index, distance_km = nearest(sites, land_blocks)
    sites["county"] = land_blocks.county.to_numpy()[index]
    sites["tract"] = land_blocks.geoid.str[:11].to_numpy()[index]
    return sites[distance_km <= MAX_KM_FROM_LAND_BLOCK].reset_index(drop=True)


def infrastructure_points(folder: Path, table: pd.DataFrame, businesses: pd.DataFrame, region: Region) -> pd.DataFrame:
    """Named points: substations, power plants, freeway exits, major airports, data centers, exchange facilities and
    rail intermodal terminals. kv is the highest voltage for power assets."""
    peeringdb = read_json(folder / "peeringdb.json")
    named = businesses[businesses.name.str.contains(DATA_CENTER_NAME, regex=True, na=False)]
    frames = [
        overture_points(table[(table["class"].map(POINT_CLASSES) != "airport") | table.name.isin(MAJOR_AIRPORTS)]),
        data_centers(peeringdb, named),
        exchanges(peeringdb),
        _intermodal(read_json(folder / "intermodal.json")),
    ]
    points = pd.concat(frames, ignore_index=True)
    inside = points.lat.between(*region.lat_range) & points.lon.between(*region.lon_range)
    return points[inside].reset_index(drop=True)


def add_places(sites: pd.DataFrame, micro: pd.DataFrame) -> None:
    """City and ZIP: the most common among the hexagon's micro-cells, else the nearest micro-cell's."""
    micro = micro.assign(h8=[h3.cell_to_parent(cell, SITE_RESOLUTION) for cell in micro.h10])
    by_site = micro.groupby("h8").agg(city=("city", most_frequent), zip=("zip", most_frequent))
    closest = nearest_index(sites, micro)
    for column in ("city", "zip"):
        own = sites.h8.map(by_site[column])
        sites[column] = own.where(own.notna() & (own != ""), micro[column].to_numpy()[closest])
    sites["area_km2"] = [h3.cell_area(cell, unit="km^2") for cell in sites.h8]


def add_people(sites: pd.DataFrame, blocks: pd.DataFrame) -> None:
    blocks = blocks.assign(h8=h3_cells(blocks, SITE_RESOLUTION))
    totals = blocks.groupby("h8")[["pobtot", "vivpar_hab"]].sum()
    sites["residents"] = sites.h8.map(totals.pobtot).fillna(0).round()
    sites["households"] = sites.h8.map(totals.vivpar_hab).fillna(0).round()
    sites["residents_per_km2"] = (sites.residents / sites.area_km2).round(1)
    sites["households_20min"] = sum_within(sites, blocks, blocks.vivpar_hab.to_numpy(), drive_radius_km(20))


def add_jobs(sites: pd.DataFrame, raw: Path, land_blocks: pd.DataFrame) -> None:
    """LODES: jobs by work block (where warehouses are) and workers by home block (who could staff them)."""
    located = land_blocks.set_index("geoid")[["lat", "lon"]]
    work = located.join(read_lodes(raw, WAC_PATTERN, "w_geocode")[["C000", WAREHOUSE_SECTOR]], how="inner")
    home = located.join(read_lodes(raw, RAC_PATTERN, "h_geocode")[LOGISTICS_SECTORS], how="inner")
    work = work.assign(h8=h3_cells(work, SITE_RESOLUTION))
    by_site = work.groupby("h8")[["C000", WAREHOUSE_SECTOR]].sum()
    sites["jobs"] = sites.h8.map(by_site.C000).fillna(0)
    sites["warehouse_jobs"] = sites.h8.map(by_site[WAREHOUSE_SECTOR]).fillna(0)
    sites["warehouse_jobs_5km"] = sum_within(sites, work, work[WAREHOUSE_SECTOR].to_numpy(), CLUSTER_RADIUS_KM)
    workers = home[LOGISTICS_SECTORS].sum(axis=1).to_numpy()
    sites["logistics_workers_30min"] = sum_within(sites, home, workers, drive_radius_km(30))


def add_flood_zones(sites: pd.DataFrame, folder: Path) -> None:
    flood = [_flood_polygon(zone["rings"]) for zone in read_json(folder / "flood_zones.json")]
    sites["flood_share"] = covered_share(sites, flood)


def add_hazards(sites: pd.DataFrame, folder: Path) -> None:
    """FEMA NRI annualized frequencies (events per year) of the hexagon's census tract."""
    tracts = pd.DataFrame(read_json(folder / "nri_tracts.json")).set_index("TRACTFIPS")
    hazard = tracts.reindex(sites.tract)
    sites["flood_frequency"] = hazard.RFLD_AFREQ.to_numpy()
    sites["storm_frequency"] = hazard[[f"{name}_AFREQ" for name in STORM_HAZARDS]].sum(axis=1, min_count=1).to_numpy()
    sites["heat_frequency"] = hazard.HWAV_AFREQ.to_numpy()
    sites["nri_risk_score"] = hazard.RISK_SCORE.to_numpy()
    for column in HAZARD_COLUMNS:
        sites[column] = sites[column].fillna(sites[column].median())


def add_existing_sites(sites: pd.DataFrame, businesses: pd.DataFrame, points: pd.DataFrame) -> None:
    """What is already there: logistics businesses (Overture) and data centers, for the learned patterns and SQL."""
    logistics = businesses[businesses.code.astype(str).isin(LOGISTICS_PLACE_CODES)]
    sites["logistics_places"] = count_in_sites(sites, logistics)
    sites["data_centers"] = count_in_sites(sites, points[points.kind == "data_center"])


def _intermodal(terminals: list[dict]) -> pd.DataFrame:
    rows = [
        dict(kind="intermodal", name=item["attributes"]["TERMINAL"], lat=item["geometry"]["y"], lon=item["geometry"]["x"], kv=0.0,
             operator=item["attributes"].get("RAIL_CO") or "")
        for item in terminals
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=POINT_COLUMNS)


def _flood_polygon(rings: list[list]) -> Polygon | None:
    """Esri rings in lon/lat: the largest is the outline; rings wound the other way are holes."""
    shells = [Polygon(ring) for ring in rings if len(ring) >= 4]
    if not shells:
        return None
    outline = max(shells, key=lambda shape: shape.area)
    clockwise = outline.exterior.is_ccw
    holes = [shape.exterior.coords for shape in shells if shape is not outline and shape.exterior.is_ccw != clockwise]
    return Polygon(outline.exterior.coords, holes)
