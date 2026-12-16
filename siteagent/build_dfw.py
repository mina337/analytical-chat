"""Builds the Dallas–Fort Worth store from public US data (downloaded by scripts/fetch_dfw.py) into the same tables as
Mexico City: businesses (Overture places), blocks (Census 2020 blocks carrying their ACS block-group attributes) and
micro (H3 res-10 cells). Daytime workers come from LODES jobs by work block instead of per-business employee bands.

    python -m siteagent.build --region dfw
"""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.neighbors import BallTree

from .build import CATEGORIES, FULL_PRECISION, business_layers, census_layers, h3_cells, most_frequent
from .geo import EARTH_RADIUS_M, street_without_unit
from .region import Region

PLACES_FILE = "overture_places.parquet"
BLOCKS_ZIP = "tl_2020_48_tabblock20.zip"
ACS_FILE = "acs_block_groups.csv"
WAC_PATTERN = "tx_wac_S000_JT00_*.csv.gz"
RAC_PATTERN = "tx_rac_S000_JT00_*.csv.gz"
SOURCE_NOTE = "Overture Maps places + Census 2020 blocks + ACS 5-year block groups + LEHD LODES 8"
COUNTY_FIPS = {
    "085": "Collin", "113": "Dallas", "121": "Denton", "139": "Ellis", "231": "Hunt", "251": "Johnson",
    "257": "Kaufman", "367": "Parker", "397": "Rockwall", "439": "Tarrant", "497": "Wise",
}  # fmt: skip
MIN_PLACE_CONFIDENCE = 0.7
CLOSED_STATUSES = ("permanently_closed", "temporarily_closed", "closed")
DUPLICATE_RADIUS_M = 40.0
# One store often has several listings (pharmacy, vision centre, garden centre, fuel): same brand within this distance
# is one store. Two genuine stores of a brand this close are rare (an airport, a mall), so a few may be merged.
STORE_FOOTPRINT_M = 150.0
CLOSED_NAME = r"\bCLOSED\b"
NOT_A_STORE_NAME = r"\bATM\b"
NOT_A_STORE_CODES = ("atm", "automotive_service", "media_service", "laundry_service", "b2b_service", "corporate_office")
DEPARTMENT_NAME = r"PHARMACY|VISION|GLASSES|OPTICAL|GARDEN|AUTO CARE|TIRE|PHOTO|BEAUTY|FUEL|BAKERY|DELI|PICKUP|MONEY|CLINIC|PORTRAIT"
# Large grocery and general-merchandise chains: Overture files them as food-and-beverage or department stores.
BIG_BOX_BRANDS = ("Walmart", "Target", "Kroger", "Tom Thumb", "Aldi")
# Overture categories whose words would mislead the word rules below ("food" in a grocery store, "department" in an ER).
EXACT_CATEGORIES = {
    "food_and_beverage_store": "food_retail",
    "food_bank": "other",
    "emergency_department": "health",
    "government_department": "office",
    "department_store": "grocery_big",
    "shopping": "retail",
}
NAME_FILL_RADIUS_M = 3000.0
OUTSIDE_REGION_M = 1500.0
MAX_WORKERS_PER_PLACE = 30000
BRANDS = {
    "Starbucks": r"STARBUCKS",
    "Dutch Bros": r"DUTCH BRO",
    "Dunkin'": r"DUNKIN",
    "Scooter's Coffee": r"SCOOTER'?S COFFEE",
    "Tim Hortons": r"TIM HORTONS",
    "7-Eleven": r"7[ -]?ELEVEN",
    "QuikTrip": r"QUIK ?TRIP|\bQT\b",
    "RaceTrac": r"RACE ?TRAC",
    "Walgreens": r"WALGREENS",
    "CVS": r"\bCVS\b",
    "Whataburger": r"WHATABURGER",
    "Chick-fil-A": r"CHICK-?FIL-?A",
    "Raising Cane's": r"RAISING CANE",
    "McDonald's": r"MCDONALD",
    "Taco Bell": r"TACO BELL",
    "Sonic": r"\bSONIC DRIVE|^SONIC$",
    "Domino's": r"DOMINO",
    "Pizza Hut": r"PIZZA HUT",
    "Subway": r"\bSUBWAY\b",
    "Planet Fitness": r"PLANET FITNESS",
    "Dollar General": r"DOLLAR GENERAL",
    "Family Dollar": r"FAMILY DOLLAR",
    "Kroger": r"\bKROGER\b",
    "Tom Thumb": r"TOM THUMB",
    "Aldi": r"\bALDI\b",
    "Walmart": r"WALMART|WAL-MART",
    "Target": r"^TARGET\b",
}
COFFEE_NAME = r"CAFE|CAFÉ|COFFEE|ESPRESSO|BARISTA|STARBUCKS|DUTCH BRO|DUNKIN|SCOOTER|TIM HORTONS|ROASTER"
# First matching rule wins; tokens are the words of an Overture category (coffee_shop → coffee, shop).
CATEGORY_RULES = [
    ("cafe", {"coffee", "cafe", "tea_room", "espresso"}),
    ("bar", {"bar", "pub", "brewery", "nightclub", "lounge", "winery", "taproom", "tavern"}),
    ("food", {"restaurant", "food", "pizza", "burger", "bakery", "dessert", "donut", "juice", "sandwich", "diner", "eatery"}),
    ("grocery_big", {"supermarket", "hypermarket", "warehouse_club", "superstore", "wholesale"}),
    ("food_retail", {"grocery", "convenience", "liquor", "butcher", "deli", "market", "gas_station", "fuel"}),
    ("hotel", {"hotel", "motel", "inn", "lodging", "resort", "hostel"}),
    ("culture", {"museum", "theater", "theatre", "gallery", "cinema", "performing", "stadium", "arena", "zoo", "aquarium"}),
    ("higher_ed", {"college", "university"}),
    ("school", {"school", "kindergarten", "preschool", "education"}),
    ("health", {"hospital", "clinic", "doctor", "dentist", "medical", "health", "urgent", "pharmacy", "physician"}),
    ("fitness_leisure", {"gym", "fitness", "yoga", "sports", "recreation", "bowling", "park", "golf", "swimming"}),
    ("retail", {"store", "shop", "retail", "boutique", "outlet", "dealer", "mall"}),
    ("office", {"office", "bank", "insurance", "lawyer", "attorney", "accountant", "real_estate", "financial", "agency"}),
]
RAIL_WORDS = {"train", "rail", "subway", "metro", "light_rail", "tram"}
OFFICE_JOB_SECTORS = ["CNS09", "CNS10", "CNS11", "CNS12", "CNS13", "CNS14", "CNS20"]
# Years of schooling for each B15003 row (adults 25+ by highest level completed).
SCHOOL_YEARS = {
    2: 0, 3: 0, 4: 0, 5: 1, 6: 2, 7: 3, 8: 4, 9: 5, 10: 6, 11: 7, 12: 8, 13: 9, 14: 10, 15: 11, 16: 12, 17: 12,
    18: 12, 19: 12.5, 20: 13.5, 21: 14, 22: 16, 23: 18, 24: 19, 25: 20,
}  # fmt: skip
AGE_18_TO_24 = ["B01001_007E", "B01001_008E", "B01001_009E", "B01001_010E", "B01001_031E", "B01001_032E", "B01001_033E", "B01001_034E"]
ACS_MISSING = -100000
BLOCK_COLUMNS = [
    "geoid", "mun", "nom_mun", "ageb", "mza", "lat", "lon", "geo", "pobtot", "p_15ymas", "graproes", "vivpar_hab",
    "vph_autom", "vph_inter", "pea", "pocupada", "p_18a24", "pob65_mas", "income",
]  # fmt: skip


def build(raw: Path, out: Path, region: Region) -> None:
    all_blocks = read_census_blocks(raw / BLOCKS_ZIP, region)
    blocks = build_blocks(raw, all_blocks)
    print("blocks", len(blocks), "residents", int(blocks.pobtot.sum()))
    jobs = read_jobs(raw)
    print("jobs", int(jobs.workers.sum()), "office", int(jobs.office_workers.sum()))
    businesses = build_businesses(raw / PLACES_FILE, all_blocks, jobs, region)
    print("businesses", len(businesses), "brands tagged", int((businesses.brand != "").sum()))
    micro = build_micro(businesses, blocks, jobs, all_blocks)
    print("micro-cells", len(micro))
    businesses.to_parquet(out / "businesses.parquet")
    blocks.to_parquet(out / "blocks.parquet")
    micro.to_parquet(out / "micro.parquet")
    (out / "manifest.json").write_text(json.dumps({"source": SOURCE_NOTE, "brands": list(BRANDS)}, indent=1))


def read_census_blocks(path: Path, region: Region) -> pd.DataFrame:
    """Every Texas block inside the region's box: internal point, population and housing units (TIGER 2020)."""
    fields = ["GEOID20", "INTPTLAT20", "INTPTLON20", "POP20", "HOUSING20"]
    with zipfile.ZipFile(path) as archive:
        member = next(name for name in archive.namelist() if name.endswith(".dbf"))
        table = read_dbf(archive.read(member), fields)
    blocks = pd.DataFrame(
        {
            "geoid": table.GEOID20.str.strip(),
            "lat": pd.to_numeric(table.INTPTLAT20, errors="coerce"),
            "lon": pd.to_numeric(table.INTPTLON20, errors="coerce"),
            "pop": pd.to_numeric(table.POP20, errors="coerce").fillna(0),
            "housing": pd.to_numeric(table.HOUSING20, errors="coerce").fillna(0),
        }
    )
    inside = blocks.lat.between(*region.lat_range) & blocks.lon.between(*region.lon_range)
    blocks = blocks[inside].reset_index(drop=True)
    blocks["county"] = blocks.geoid.str[2:5].map(COUNTY_FIPS).fillna("")
    return blocks


def build_blocks(raw: Path, all_blocks: pd.DataFrame) -> pd.DataFrame:
    """Census blocks of the 11 counties, with ACS block-group attributes spread by population (counts) or carried
    as they are (mean schooling, median income), and employed residents from LODES by home block."""
    blocks = all_blocks[all_blocks.county != ""].copy()
    blocks["block_group"] = blocks.geoid.str[:12]
    acs = read_acs(raw / ACS_FILE)
    blocks = blocks.merge(acs, left_on="block_group", right_index=True, how="left")
    person_share = _share_within(blocks, "pop")
    household_share = _share_within(blocks, "housing")
    employed = read_lodes(raw, RAC_PATTERN, "h_geocode").C000
    table = pd.DataFrame(
        {
            "geoid": blocks.geoid,
            "mun": blocks.geoid.str[2:5],
            "nom_mun": blocks.county,
            "ageb": blocks.geoid.str[5:12],
            "mza": blocks.geoid.str[12:],
            "lat": blocks.lat,
            "lon": blocks.lon,
            "geo": "block",
            "pobtot": blocks["pop"],
            "p_15ymas": blocks.adults_25 * person_share,
            "graproes": blocks.school_years,
            "vivpar_hab": blocks.households * household_share,
            "vph_autom": blocks.households_with_car * household_share,
            "vph_inter": blocks.households_with_internet * household_share,
            "pea": np.nan,
            "pocupada": blocks.geoid.map(employed).fillna(0),
            "p_18a24": blocks.age_18_24 * person_share,
            "pob65_mas": np.nan,
            "income": blocks.median_income,
        }
    )[BLOCK_COLUMNS]
    table = table[(table.pobtot > 0) | (table.pocupada > 0)].reset_index(drop=True)
    table["h10"] = h3_cells(table, 10)
    return table


def read_jobs(raw: Path) -> pd.DataFrame:
    """LODES jobs by work block (all jobs, office sectors), placed at the block's internal point."""
    wac = read_lodes(raw, WAC_PATTERN, "w_geocode")
    jobs = pd.DataFrame({"workers": wac.C000, "office_workers": wac[OFFICE_JOB_SECTORS].sum(axis=1)})
    return jobs[jobs.workers > 0]


def build_businesses(path: Path, all_blocks: pd.DataFrame, jobs: pd.DataFrame, region: Region) -> pd.DataFrame:
    places = read_places(path, region)
    nearest, distance = _nearest(places, all_blocks)
    county = all_blocks.county.to_numpy()[nearest]
    places = places[(county != "") & (distance <= OUTSIDE_REGION_M)].copy()
    places["block"] = all_blocks.geoid.to_numpy()[nearest][places.index]
    places["county"] = county[places.index]
    places = places.reset_index(drop=True)
    upper_names = places.name.str.upper()
    places["category"] = places.code.map(category_of)
    places["brand"] = _brands_of(places.brand_name.str.upper().where(places.brand_name != "", upper_names), places)
    places = _without_duplicates(places)
    places.loc[places.brand.isin(BIG_BOX_BRANDS), "category"] = "grocery_big"
    upper_names = places.name.str.upper()
    places["coffee"] = (places.category == "cafe") & upper_names.str.contains(COFFEE_NAME, regex=True)
    places["transit"] = places.code.map(transit_of)
    places["workers"] = _allocated_workers(places, jobs, all_blocks)
    places["activity"] = places.code.str.replace("_", " ").str.capitalize()
    places["center_type"], places["center_name"], places["unit_type"] = "", "", "Fijo"
    places["year"] = pd.array([pd.NA] * len(places), dtype="Int16")
    places["h9"] = h3_cells(places, 9)
    places["h10"] = h3_cells(places, 10)
    columns = [
        "id", "name", "code", "activity", "street", "city", "center_type", "center_name", "county", "unit_type",
        "lat", "lon", "zip", "workers", "year", "category", "brand", "coffee", "transit", "h9", "h10", "confidence",
    ]  # fmt: skip
    return places[columns]


def build_micro(businesses: pd.DataFrame, blocks: pd.DataFrame, jobs: pd.DataFrame, all_blocks: pd.DataFrame) -> pd.DataFrame:
    """Cells from places (counts by category), census blocks (residents) and LODES (workers by work block)."""
    job_cells = _job_layers(jobs, all_blocks)
    places = business_layers(businesses).drop(columns=["workers", "office_workers"])
    micro = places.join(census_layers(blocks), how="outer").join(job_cells, how="outer").fillna(0)
    missing = [f"n_{category}" for category in CATEGORIES if f"n_{category}" not in micro]
    micro = micro.assign(**dict.fromkeys(missing, 0.0))
    micro.index.name = "h10"
    micro = micro.reset_index()
    centres = np.array([h3.cell_to_latlng(cell) for cell in micro.h10])
    micro["lat"], micro["lon"] = centres[:, 0], centres[:, 1]
    micro["h9"] = [h3.cell_to_parent(cell, 9) for cell in micro.h10]
    micro["county"] = _county_of_cells(micro, businesses, blocks)
    for column in ("city", "zip"):
        micro[column] = _area_names(micro, businesses, column)
    for column in micro.columns:
        if micro[column].dtype == float and column not in FULL_PRECISION:
            micro[column] = micro[column].astype("float32")
    return micro


def read_places(path: Path, region: Region) -> pd.DataFrame:
    """Overture places, flattened: open places with a name and a category, at or above the confidence floor."""
    table = pq.read_table(path)
    lat, lon = _point_coordinates(table)
    places = pd.DataFrame(
        {
            "id": _column(table, "id"),
            "name": _column(table, "names", "primary"),
            "code": _category_code(table),
            "brand_name": _column(table, "brand", "names", "primary"),
            "confidence": pd.to_numeric(_column(table, "confidence"), errors="coerce").fillna(0),
            "status": _column(table, "operating_status"),
            "street": _street(_address_field(table, "freeform")),
            "city": _address_field(table, "locality").str.title(),
            "zip": _address_field(table, "postcode").str[:5],
            "lat": lat,
            "lon": lon,
        }
    )
    keep = (
        (places.name != "")
        & (places.code != "")
        & (places.confidence >= MIN_PLACE_CONFIDENCE)
        & ~places.status.isin(CLOSED_STATUSES)
        & ~places.name.str.upper().str.contains(CLOSED_NAME, regex=True)
        & places.lat.between(*region.lat_range)
        & places.lon.between(*region.lon_range)
    )
    print(f"places {len(places)} → kept {int(keep.sum())} (named, categorised, open, not closed, confidence ≥ {MIN_PLACE_CONFIDENCE})")
    return places[keep].drop(columns="status").reset_index(drop=True)


def read_acs(path: Path) -> pd.DataFrame:
    """Per block group: adults 25+, their mean years of schooling, households, with a car, with internet, people
    aged 18-24 and median household income."""
    acs = pd.read_csv(path, dtype=str)
    acs.index = acs.state + acs.county + acs.tract + acs["block group"]
    values = acs.filter(regex=r"^B\d").apply(pd.to_numeric, errors="coerce")
    values = values.where(values > ACS_MISSING)
    adults = values.B15003_001E
    years = sum(values[f"B15003_{row:03d}E"] * years for row, years in SCHOOL_YEARS.items())
    households = values.B25044_001E
    return pd.DataFrame(
        {
            "adults_25": adults,
            "school_years": (years / adults.replace(0, np.nan)).round(2),
            "households": households,
            "households_with_car": (households - values.B25044_003E - values.B25044_010E).clip(lower=0),
            "households_with_internet": values.B28002_002E,
            "age_18_24": values[AGE_18_TO_24].sum(axis=1),
            "median_income": values.B19013_001E,
        }
    )


def read_lodes(raw: Path, pattern: str, geocode: str) -> pd.DataFrame:
    """The newest LODES file matching the pattern, indexed by 15-digit block GEOID."""
    path = sorted(raw.glob(pattern))[-1]
    frame = pd.read_csv(path, dtype={geocode: str})
    return frame.set_index(geocode).drop(columns=["createdate"], errors="ignore")


def read_dbf(data: bytes, fields: list[str]) -> pd.DataFrame:
    """The named text fields of a dBASE table (a shapefile's attributes), read without a GIS library."""
    records, header_length, record_length = struct.unpack("<IHH", data[4:12])
    layout, offset = {}, 1
    for start in range(32, header_length - 1, 32):
        descriptor = data[start : start + 32]
        if descriptor[0] == 0x0D:
            break
        name, length = descriptor[:11].split(b"\0")[0].decode(), descriptor[16]
        layout[name] = (offset, length)
        offset += length
    rows = np.frombuffer(data, dtype=np.uint8, count=records * record_length, offset=header_length).reshape(records, record_length)
    wanted = {name: span for name, span in layout.items() if name in fields}
    return pd.DataFrame({name: _text_field(rows, start, length) for name, (start, length) in wanted.items()})


def category_of(code: str) -> str:
    if not code:
        return "other"
    if code in EXACT_CATEGORIES:
        return EXACT_CATEGORIES[code]
    words = set(code.split("_")) | {code}
    for category, tokens in CATEGORY_RULES:
        if words & tokens or any(token in code for token in tokens if "_" in token):
            return category
    return "other"


def transit_of(code: str) -> str:
    if "station" not in code and "stop" not in code:
        return ""
    words = set(code.split("_"))
    if words & RAIL_WORDS or "light_rail" in code:
        return "rail"
    return "bus" if "bus" in words else ""


def _category_code(table) -> pd.Series:
    """Overture's basic category, else its taxonomy's primary, else the older categories.primary."""
    candidates = [_column(table, "basic_category"), _column(table, "taxonomy", "primary"), _column(table, "categories", "primary")]
    result = candidates[0]
    for candidate in candidates[1:]:
        result = result.where(result != "", candidate)
    return result


def _text_field(rows: np.ndarray, start: int, length: int) -> np.ndarray:
    return rows[:, start : start + length].copy().view(f"S{length}").ravel().astype(str)


def _column(table, *path: str) -> pd.Series:
    """A nested field of an Arrow table as text ('' when the field or the value is missing)."""
    if path[0] not in table.column_names:
        return pd.Series([""] * table.num_rows)
    array = table.column(path[0]).combine_chunks()
    for name in path[1:]:
        if array.type.num_fields == 0 or array.type.get_field_index(name) < 0:
            return pd.Series([""] * table.num_rows)
        array = pc.struct_field(array, name)
    return pd.Series(array.to_pandas()).astype("object").where(lambda values: values.notna(), "").astype(str)


def _address_field(table, name: str) -> pd.Series:
    if "addresses" not in table.column_names:
        return pd.Series([""] * table.num_rows)
    addresses = table.column("addresses").to_pylist()
    return pd.Series([(entries[0] or {}).get(name) or "" if entries else "" for entries in addresses]).astype(str)


def _point_coordinates(table) -> tuple[np.ndarray, np.ndarray]:
    """Point positions from the bbox struct when present, otherwise from the WKB geometry."""
    if "bbox" in table.column_names:
        bbox = table.column("bbox").combine_chunks()
        lon = pc.struct_field(bbox, "xmin").to_numpy(zero_copy_only=False)
        lat = pc.struct_field(bbox, "ymin").to_numpy(zero_copy_only=False)
        return lat.astype(float), lon.astype(float)
    points = [_wkb_point(value) for value in table.column("geometry").to_pylist()]
    return np.array([point[1] for point in points]), np.array([point[0] for point in points])


def _wkb_point(value: bytes) -> tuple[float, float]:
    byte_order = "<" if value[0] == 1 else ">"
    return struct.unpack(f"{byte_order}dd", value[5:21])


def _street(freeform: pd.Series) -> pd.Series:
    """Street name without the house or suite number: '6100 W Park Blvd Ste 200' → 'W Park Blvd'."""
    street = freeform.str.split(",").str[0].str.replace(r"^\s*[\d\-]+[A-Z]?\s+", "", regex=True).str.strip().str.title()
    return street_without_unit(street)


def _brands_of(upper_names: pd.Series, places: pd.DataFrame) -> pd.Series:
    """First matching brand per name. A brand's offices, ATMs and service listings are not stores."""
    brands = pd.Series("", index=upper_names.index)
    for brand, pattern in BRANDS.items():
        brands[(brands == "") & upper_names.str.contains(pattern, regex=True)] = brand
    not_a_store = (
        places.category.eq("office")
        | places.code.isin(NOT_A_STORE_CODES)
        | places.name.str.upper().str.contains(NOT_A_STORE_NAME, regex=True)
    )
    brands[not_a_store] = ""
    return brands


def _without_duplicates(places: pd.DataFrame) -> pd.DataFrame:
    """Overture conflates several sources; the same store can appear twice a few metres apart. Keep one record of
    each exact name within 40 m, and one record of each brand within a store's footprint (150 m), preferring the
    store itself over its departments ("Walmart Supercenter" over "Walmart Pharmacy"), then the most confident."""
    department = places.name.str.upper().str.contains(DEPARTMENT_NAME, regex=True) & (places.brand != "")
    places = places.assign(department=department).sort_values(["department", "confidence"], ascending=[True, False])
    places = _one_per_brand_footprint(places).drop(columns="department")
    key = places.brand.where(places.brand != "", places.name.str.upper())
    cell = [h3.latlng_to_cell(lat, lon, 11) for lat, lon in zip(places.lat, places.lon)]
    duplicate = pd.DataFrame({"key": key, "cell": cell}, index=places.index).duplicated()
    places = places[~duplicate]
    tree = BallTree(np.radians(places[["lat", "lon"]].to_numpy()), metric="haversine")
    neighbours = tree.query_radius(np.radians(places[["lat", "lon"]].to_numpy()), r=DUPLICATE_RADIUS_M / EARTH_RADIUS_M)
    keys = key[places.index].to_numpy()
    keep = np.ones(len(places), dtype=bool)
    for i, near in enumerate(neighbours):
        if keep[i]:
            keep[[j for j in near if j > i and keys[j] == keys[i]]] = False
    return places[keep].sort_index().reset_index(drop=True)


def _one_per_brand_footprint(places: pd.DataFrame) -> pd.DataFrame:
    """Drops a branded record when an earlier record (in the given order) of the same brand lies within 150 m."""
    branded = places[places.brand != ""]
    tree = BallTree(np.radians(branded[["lat", "lon"]].to_numpy()), metric="haversine")
    neighbours = tree.query_radius(np.radians(branded[["lat", "lon"]].to_numpy()), r=STORE_FOOTPRINT_M / EARTH_RADIUS_M)
    brands = branded.brand.to_numpy()
    keep = np.ones(len(branded), dtype=bool)
    for i, near in enumerate(neighbours):
        if keep[i]:
            keep[[j for j in near if j > i and brands[j] == brands[i]]] = False
    return places.drop(index=branded.index[~keep])


def _allocated_workers(places: pd.DataFrame, jobs: pd.DataFrame, all_blocks: pd.DataFrame) -> pd.Series:
    """A block's LODES jobs shared equally among the places in it; jobs in a block with no place go to the nearest
    place within 3 km (an approximation: LODES names no employer). Area totals then match LODES."""
    job_blocks = all_blocks[all_blocks.county != ""].set_index("geoid")[["lat", "lon"]].join(jobs.workers, how="inner")
    orphans = job_blocks[~job_blocks.index.isin(set(places.block))]
    nearest, distance = _nearest(orphans, places)
    adopted = pd.Series(orphans.workers.to_numpy(), index=places.block.to_numpy()[nearest])[distance <= NAME_FILL_RADIUS_M]
    block_jobs = job_blocks.workers.add(adopted.groupby(level=0).sum(), fill_value=0)
    per_block = places.groupby("block").size()
    share = places.block.map(block_jobs).fillna(0) / places.block.map(per_block)
    return share.clip(upper=MAX_WORKERS_PER_PLACE).round().astype("int32")


def _job_layers(jobs: pd.DataFrame, all_blocks: pd.DataFrame) -> pd.DataFrame:
    """Jobs in the region's counties, summed by the H3 cell of their block's internal point."""
    in_region = all_blocks[all_blocks.county != ""].set_index("geoid")[["lat", "lon"]]
    placed = jobs.join(in_region, how="inner")
    placed["h10"] = h3_cells(placed, 10)
    return placed.groupby("h10")[["workers", "office_workers"]].sum()


def _county_of_cells(micro: pd.DataFrame, businesses: pd.DataFrame, blocks: pd.DataFrame) -> pd.Series:
    by_blocks = blocks.groupby("h10").nom_mun.agg(most_frequent)
    by_places = businesses.groupby("h10").county.agg(most_frequent)
    return micro.h10.map(by_blocks).fillna(micro.h10.map(by_places)).fillna("")


def _area_names(micro: pd.DataFrame, businesses: pd.DataFrame, column: str) -> pd.Series:
    """A cell's city or ZIP: the most common among its places, else the nearest named place within 3 km, so that
    residential cells with no businesses still belong to their city."""
    named = businesses[businesses[column] != ""]
    dominant = named.groupby("h10")[column].agg(most_frequent)
    names = micro.h10.map(dominant)
    unnamed = names.isna()
    if unnamed.any() and len(named):
        nearest, distance = _nearest(micro[unnamed], named)
        filled = np.where(distance <= NAME_FILL_RADIUS_M, named[column].to_numpy()[nearest], "")
        names[unnamed] = filled
    return names.fillna("")


def _nearest(points: pd.DataFrame, reference: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    tree = BallTree(np.radians(reference[["lat", "lon"]].to_numpy()), metric="haversine")
    distance, index = tree.query(np.radians(points[["lat", "lon"]].to_numpy()), k=1)
    return index[:, 0], distance[:, 0] * EARTH_RADIUS_M


def _share_within(blocks: pd.DataFrame, column: str) -> pd.Series:
    """Each block's share of its block group's total (population or housing units)."""
    total = blocks.groupby("block_group")[column].transform("sum")
    return (blocks[column] / total.replace(0, np.nan)).fillna(0)
