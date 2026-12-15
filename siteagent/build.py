"""Builds a region's feature store. This module builds Mexico City from raw INEGI DENUE, Censo 2020 and (optional)
OSM extracts; another region is built by siteagent/build_<region>.py, which writes the same tables.

Outputs in the region's store: businesses.parquet, blocks.parquet, micro.parquet (H3 res-10 cells with summed layers)
and osm_*.parquet where OSM extracts exist.

    python -m siteagent.build                     Mexico City: data/raw → data/store
    python -m siteagent.build --region dfw        Dallas–Fort Worth: data/raw/dfw → its store
"""

from __future__ import annotations

import argparse
import importlib
import io
import json
import re
import zipfile
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from .region import Region, load_region

DENUE_ZIP = "denue_09_csv.zip"
CENSUS_ZIP = "ageb_mza_urbana_09_cpv2020_csv.zip"
OSM_POIS = "osm_06000.json"
OSM_STREETS = "osm_streets_06000.json"
DATA_MEMBER = r"conjunto_de_datos/.*\.csv$"
SOURCE_NOTE = "INEGI DENUE 05/2026 + Censo 2020 (AGEB/manzana) + OSM 06000"
CALIBRATION_REGION = "cdmx"

BRANDS = {
    "Starbucks": r"STARBUCKS",
    "Cielito Querido": r"CIELITO QUERIDO",
    "Punta del Cielo": r"PUNTA DEL CIELO",
    "Italian Coffee": r"ITALIAN COFFEE",
    "Tim Hortons": r"TIM HORTONS",
    "Juan Valdez": r"JUAN VALDEZ",
    "Oxxo": r"\bOXXO\b",
    "7-Eleven": r"7[ -]?ELEVEN",
    "Circle K": r"CIRCLE K|CIRCULO K",
    "Farmacias Similares": r"FARMACIAS? SIMILARES|DR\.? SIMI",
    "Farmacias del Ahorro": r"FARMACIAS? DEL AHORRO",
    "Farmacia Guadalajara": r"FARMACIAS? GUADALAJARA",
    "Chedraui": r"CHEDRAUI",
    "Walmart": r"WALMART|WAL-MART",
    "Bodega Aurrera": r"BODEGA AURRERA",
    "Domino's": r"DOMINO",
    "Little Caesars": r"LITTLE CAESAR",
    "KFC": r"\bKFC\b|KENTUCKY",
    "Burger King": r"BURGER KING",
    "Subway": r"\bSUBWAY\b",
    "Sanborns": r"SANBORNS",
    "Vips": r"\bVIPS\b",
    "Smart Fit": r"SMART ?FIT",
    "Krispy Kreme": r"KRISPY",
}
STORE_SECTORS = ["46", "72", "71", "81"]
COFFEE_NAME = r"CAFE|CAFÉ|COFFEE|STARBUCKS|CIELITO|PUNTA DEL CIELO|ITALIAN COFFEE|TIM HORTONS|JUAN VALDEZ|BARISTA|ESPRESSO"
WORKERS_BY_BAND = {
    "0 a 5 personas": 3,
    "6 a 10 personas": 8,
    "11 a 30 personas": 20,
    "31 a 50 personas": 40,
    "51 a 100 personas": 75,
    "101 a 250 personas": 175,
    "251 y más personas": 300,
}
TRANSIT_CODES = {"485114": "metro", "485113": "trolley_lightrail", "485115": "brt"}
OFFICE_SECTORS = ("51", "52", "53", "54", "55", "56", "93")
CATEGORY_PREFIXES = [
    ("7225", "food"),
    ("7224", "bar"),
    ("4621", "grocery_big"),
    ("461", "food_retail"),
    ("46", "retail"),
    ("7211", "hotel"),
    ("712", "culture"),
    ("7111", "culture"),
    ("7131", "culture"),
    ("6113", "higher_ed"),
    ("6112", "higher_ed"),
    ("611", "school"),
    ("622", "health"),
    ("621", "health"),
    ("7139", "fitness_leisure"),
]
CATEGORIES = [
    "cafe", "food", "bar", "grocery_big", "food_retail", "retail", "hotel", "culture", "higher_ed", "school",
    "health", "fitness_leisure", "office", "other",
]  # fmt: skip
MALL_CENTERS = ["CENTRO Y PLAZA COMERCIAL", "EDIFICIO COMERCIAL Y DE SERVICIOS"]
DENUE_COLUMNS = {
    "id": "id",
    "nom_estab": "name",
    "codigo_act": "code",
    "nombre_act": "activity",
    "per_ocu": "per_ocu",
    "nom_vial": "street",
    "nomb_asent": "colonia",
    "tipoCenCom": "center_type",
    "nom_CenCom": "center_name",
    "cod_postal": "cod_postal",
    "cve_mun": "mun",
    "municipio": "alcaldia",
    "ageb": "ageb",
    "manzana": "mza",
    "tipoUniEco": "unit_type",
    "latitud": "latitud",
    "longitud": "longitud",
    "fecha_alta": "fecha_alta",
}
CENSUS_IDS = ["MUN", "NOM_MUN", "AGEB", "MZA"]
CENSUS_MEASURES = ["POBTOT", "P_15YMAS", "GRAPROES", "VIVPAR_HAB", "VPH_AUTOM", "VPH_INTER", "PEA", "POCUPADA", "P_18A24", "POB65_MAS"]
BLOCK_COLUMNS = ["mun", "nom_mun", "ageb", "mza", "lat", "lon", "geo", *[measure.lower() for measure in CENSUS_MEASURES]]
MICRO_CENSUS_SUMS = ["pobtot", "p_15ymas", "school_x", "p15_w", "vivpar_hab", "vph_autom", "vph_inter", "pocupada", "p_18a24"]
FULL_PRECISION = ("lat", "lon", "school_x")
OSM_KEYS = ("shop", "amenity", "tourism", "railway", "highway", "public_transport", "leisure")

INFRASTRUCTURE_DIR = "infrastructure"  # site-grid inputs (warehouse and data-center layers), built by build_sites.py


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", default=CALIBRATION_REGION)
    parser.add_argument("--raw", help="raw inputs; default data/raw, or data/raw/<region> for other regions")
    parser.add_argument("--out", help="default: the region's store folder")
    parser.add_argument("--sites-only", action="store_true", help="rebuild only the site grid (warehouse / data-center layers)")
    arguments = parser.parse_args()
    region = load_region(arguments.region)
    default_raw = Path("data/raw") if region.key == CALIBRATION_REGION else Path("data/raw") / region.key
    raw, out = Path(arguments.raw or default_raw), Path(arguments.out or region.store_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not arguments.sites_only:
        build_region(raw, out, region)
    if (raw / INFRASTRUCTURE_DIR).exists():
        importlib.import_module("siteagent.build_sites").build(raw, out, region)


def build_region(raw: Path, out: Path, region: Region) -> None:
    if region.key == CALIBRATION_REGION:
        build_cdmx(raw, out)
    else:
        importlib.import_module(f"siteagent.build_{region.key}").build(raw, out, region)


def build_cdmx(raw: Path, out: Path) -> None:
    businesses = build_businesses(raw)
    print("businesses", len(businesses), "brands tagged", (businesses.brand != "").sum())
    blocks = build_blocks(raw, businesses)
    print("blocks", len(blocks), "pop", int(blocks.pobtot.sum()), blocks.geo.value_counts().to_dict())
    micro = build_micro(businesses, blocks)
    print("micro-cells", len(micro))
    businesses.to_parquet(out / "businesses.parquet")
    blocks.to_parquet(out / "blocks.parquet")
    micro.to_parquet(out / "micro.parquet")
    build_osm(raw, out)
    (out / "manifest.json").write_text(json.dumps({"source": SOURCE_NOTE, "brands": list(BRANDS)}, indent=1))


def build_businesses(raw: Path) -> pd.DataFrame:
    frame = _csv_from_zip(raw / DENUE_ZIP, usecols=list(DENUE_COLUMNS)).rename(columns=DENUE_COLUMNS)
    frame["lat"] = pd.to_numeric(frame.pop("latitud"), errors="coerce")
    frame["lon"] = pd.to_numeric(frame.pop("longitud"), errors="coerce")
    frame = frame.dropna(subset=["lat", "lon"])
    region = load_region(CALIBRATION_REGION)
    frame = frame[frame.lat.between(*region.lat_range) & frame.lon.between(*region.lon_range)]
    frame["cp"] = frame.pop("cod_postal").fillna("").str.strip().str.zfill(5)
    frame["workers"] = frame.pop("per_ocu").map(WORKERS_BY_BAND).fillna(3).astype("int16")
    frame["year"] = pd.to_numeric(frame.pop("fecha_alta").str[:4], errors="coerce").astype("Int16")
    frame["name"] = frame["name"].fillna("").str.strip()
    frame["alcaldia"] = frame["alcaldia"].str.strip()
    frame["category"] = frame["code"].map(category_of)
    upper_names = frame["name"].str.upper()
    frame["brand"] = _brands_of(upper_names, frame["code"])
    frame["coffee"] = (frame["category"] == "cafe") & upper_names.str.contains(COFFEE_NAME, regex=True)
    frame["transit"] = frame["code"].map(TRANSIT_CODES).fillna("")
    frame["h9"] = h3_cells(frame, 9)
    frame["h10"] = h3_cells(frame, 10)
    return frame.reset_index(drop=True)


def build_blocks(raw: Path, businesses: pd.DataFrame) -> pd.DataFrame:
    """Census blocks have no coordinates; place each at the centroid of its DENUE businesses, falling back to its
    AGEB centroid (graded later as lower geocoding precision)."""
    census = _csv_from_zip(raw / CENSUS_ZIP, usecols=CENSUS_IDS + CENSUS_MEASURES)
    census = census[(census.MZA != "000") & (census.AGEB != "0000")].copy()
    for measure in CENSUS_MEASURES:
        census[measure] = pd.to_numeric(census[measure], errors="coerce")
    block_centres = businesses.groupby(["mun", "ageb", "mza"])[["lat", "lon"]].mean().reset_index()
    ageb_centres = (
        businesses.groupby(["mun", "ageb"])[["lat", "lon"]].mean().reset_index().rename(columns={"lat": "ageb_lat", "lon": "ageb_lon"})
    )
    census = census.merge(block_centres, left_on=["MUN", "AGEB", "MZA"], right_on=["mun", "ageb", "mza"], how="left")
    census = census.merge(ageb_centres, left_on=["MUN", "AGEB"], right_on=["mun", "ageb"], how="left", suffixes=("", "_ageb"))
    census["geo"] = np.where(census.lat.notna(), "block", np.where(census.ageb_lat.notna(), "ageb", ""))
    census["lat"] = census.lat.fillna(census.ageb_lat)
    census["lon"] = census.lon.fillna(census.ageb_lon)
    census = census.dropna(subset=["lat"])
    blocks = census.rename(columns=str.lower)
    blocks = blocks.loc[:, ~blocks.columns.duplicated()][BLOCK_COLUMNS].copy()
    blocks["h10"] = h3_cells(blocks, 10)
    return blocks.reset_index(drop=True)


def build_micro(businesses: pd.DataFrame, blocks: pd.DataFrame) -> pd.DataFrame:
    micro = business_layers(businesses).join(census_layers(blocks), how="outer").fillna(0)
    micro.index.name = "h10"
    micro = micro.reset_index()
    centres = np.array([h3.cell_to_latlng(cell) for cell in micro.h10])
    micro["lat"], micro["lon"] = centres[:, 0], centres[:, 1]
    micro["h9"] = [h3.cell_to_parent(cell, 9) for cell in micro.h10]
    for column in ["alcaldia", "colonia", "cp"]:
        dominant = businesses.groupby("h10")[column].agg(most_frequent)
        micro[column] = micro.h10.map(dominant).fillna("")
    for column in micro.columns:
        if micro[column].dtype == float and column not in FULL_PRECISION:
            micro[column] = micro[column].astype("float32")
    return micro


def build_osm(raw: Path, out: Path) -> None:
    pois_path = raw / OSM_POIS
    if not pois_path.exists():
        return
    pois = pd.DataFrame(json.loads(pois_path.read_text())).dropna(subset=["lat"])
    pois["key"] = pois.tags.apply(_osm_key)
    pois["name"] = pois.tags.apply(_tag("name"))
    pois["brand"] = pois.tags.apply(_tag("brand"))
    pois[["id", "lat", "lon", "key", "name", "brand"]].to_parquet(out / "osm_pois.parquet")
    streets_path = raw / OSM_STREETS
    if streets_path.exists():
        streets = json.loads(streets_path.read_text())
        named = [{"name": street["n"], "coords": json.dumps(street["g"])} for street in streets if street.get("n")]
        pd.DataFrame(named).to_parquet(out / "osm_streets.parquet")


def category_of(code: str) -> str:
    if code == "722515":
        return "cafe"
    if code == "462112":
        return "grocery_big"
    for prefix, category in CATEGORY_PREFIXES:
        if code.startswith(prefix):
            return category
    return "office" if code[:2] in OFFICE_SECTORS else "other"


def business_layers(businesses: pd.DataFrame) -> pd.DataFrame:
    by_cell = businesses.groupby("h10")
    layers = pd.DataFrame(
        {
            "units": by_cell.size(),
            "workers": by_cell.workers.sum(),
            "office_workers": _count(businesses, businesses.category == "office", "workers"),
            "coffee": _count(businesses, businesses.coffee),
            "chain_coffee": _count(businesses, businesses.coffee & businesses.brand.ne("")),
            "mall_units": _count(businesses, businesses.center_type.isin(MALL_CENTERS)),
            "market_units": _count(businesses, businesses.center_type.eq("MERCADO PUBLICO")),
            "street_vendors": _count(businesses, businesses.unit_type.eq("Semifijo")),
            "new_units": _count(businesses, businesses.year >= 2024),
            "transit": _count(businesses, businesses.transit.ne("")),
        }
    )
    categories = pd.crosstab(businesses.h10, businesses.category).reindex(columns=CATEGORIES, fill_value=0).add_prefix("n_")
    return layers.join(categories, how="outer")


def census_layers(blocks: pd.DataFrame) -> pd.DataFrame:
    has_schooling = blocks.graproes.notna()
    weighted = blocks.assign(
        school_x=blocks.graproes * blocks.p_15ymas.where(has_schooling),
        p15_w=blocks.p_15ymas.where(has_schooling),
    )
    return weighted.groupby("h10")[MICRO_CENSUS_SUMS].sum(min_count=1)


def h3_cells(frame: pd.DataFrame, resolution: int) -> list[str]:
    return [h3.latlng_to_cell(lat, lon, resolution) for lat, lon in zip(frame.lat, frame.lon)]


def most_frequent(values: pd.Series) -> str:
    return values.value_counts().index[0] if len(values.dropna()) else ""


def _brands_of(upper_names: pd.Series, codes: pd.Series) -> pd.Series:
    """First matching brand per name; offices and warehouses of a brand are not stores."""
    brands = pd.Series("", index=upper_names.index)
    for brand, pattern in BRANDS.items():
        brands[(brands == "") & upper_names.str.contains(pattern, regex=True)] = brand
    brands[brands.ne("") & ~codes.str[:2].isin(STORE_SECTORS)] = ""
    return brands


def _count(businesses: pd.DataFrame, mask: pd.Series, column: str | None = None) -> pd.Series:
    selected = businesses[mask].groupby("h10")
    return selected[column].sum() if column else selected.size()


def _csv_from_zip(path: Path, **read_options) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        member = next(name for name in archive.namelist() if re.search(DATA_MEMBER, name))
        with archive.open(member) as handle:
            return pd.read_csv(io.TextIOWrapper(handle, encoding="latin-1"), dtype=str, **read_options)


def _osm_key(tags: dict) -> str:
    return next((f"{key}={tags[key]}" for key in OSM_KEYS if key in tags), "other")


def _tag(name: str):
    def read(tags: dict) -> str:
        return tags.get(name, "")

    return read


if __name__ == "__main__":
    main()
