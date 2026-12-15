"""Downloads the public inputs for the Dallas–Fort Worth region into data/raw/dfw. Run it anywhere with open internet:

    make fetch-dfw          (or: pip install overturemaps && python scripts/fetch_dfw.py)

Everything is free and public, about 450 MB in all. Files already downloaded are skipped, so a rerun resumes.
  overture_places.parquet   Overture Maps places in the region's box (businesses, brands, categories, addresses)
  tl_2020_48_tabblock20.zip Census 2020 blocks for Texas: internal point, population, housing units
  tx_wac_*.csv.gz           LEHD LODES jobs by work block and industry sector
  tx_rac_*.csv.gz           LEHD LODES workers by home block and industry sector
  acs_block_groups.csv      ACS 5-year by block group: income, education, vehicles, internet, age 18-24
"""

from __future__ import annotations

import csv
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import fetch_dfw_infrastructure
from fetch_dfw_infrastructure import overture_downloader

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "dfw"
BOUNDING_BOX = "-98.15,32.0,-95.8,33.45"
STATE_FIPS = "48"
COUNTY_FIPS = {
    "085": "Collin", "113": "Dallas", "121": "Denton", "139": "Ellis", "231": "Hunt", "251": "Johnson",
    "257": "Kaufman", "367": "Parker", "397": "Rockwall", "439": "Tarrant", "497": "Wise",
}  # fmt: skip
BLOCKS_URL = "https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/tl_2020_48_tabblock20.zip"
LODES_URL = "https://lehd.ces.census.gov/data/lodes/LODES8/tx/{kind}/tx_{kind}_S000_JT00_{year}.csv.gz"
LODES_YEARS = (2024, 2023, 2022)
ACS_SUMMARY_URL = "https://www2.census.gov/programs-surveys/acs/summary_file/{year}/table-based-SF/data/5YRData/acsdt5y{year}-{table}.dat"
BLOCK_GROUP_PREFIX = "1500000US48"
ACS_YEARS = (2024, 2023)
ACS_VARIABLES = [
    "B01003_001E", "B19013_001E", "B25044_001E", "B25044_003E", "B25044_010E", "B28002_001E", "B28002_002E",
    *[f"B15003_{index:03d}E" for index in range(1, 26)],
    *[f"B01001_{index:03d}E" for index in (7, 8, 9, 10, 31, 32, 33, 34)],
]  # fmt: skip
USER_AGENT = {"User-Agent": "atlas-site-selection/1.0 (public data download)"}


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    fetch_overture_places(RAW_DIR / "overture_places.parquet")
    download(BLOCKS_URL, RAW_DIR / Path(BLOCKS_URL).name)
    for kind in ("wac", "rac"):
        fetch_latest_lodes(kind)
    fetch_acs(RAW_DIR / "acs_block_groups.csv")
    fetch_dfw_infrastructure.main()
    print(f"\nDone. Files are in {RAW_DIR}. Next: make data REGION=dfw")


def fetch_overture_places(target: Path) -> None:
    if target.exists():
        print(f"have {target.name}")
        return
    downloader = overture_downloader()
    print("downloading Overture places for the DFW box (a few minutes)…", flush=True)
    command = [downloader, "download", f"--bbox={BOUNDING_BOX}", "-f", "geoparquet", "--type=place", "-o", str(target)]
    subprocess.run(command, check=True)


def fetch_latest_lodes(kind: str) -> None:
    for year in LODES_YEARS:
        url = LODES_URL.format(kind=kind, year=year)
        target = RAW_DIR / Path(url).name
        if target.exists() or download(url, target, missing_ok=True):
            return
    sys.exit(f"No LODES {kind} file found for years {LODES_YEARS}")


def fetch_acs(target: Path) -> None:
    """The Census API now wants a key, so this reads the keyless table-based summary files and keeps the region's block
    groups, writing the same columns the API returned (one column per variable, then state, county, tract, block group)."""
    if target.exists():
        print(f"have {target.name}")
        return
    for year in ACS_YEARS:
        columns = _acs_summary_columns(year)
        if columns:
            _write_acs(target, columns, year)
            return
    sys.exit(f"ACS 5-year block groups not available for {ACS_YEARS}")


def download(url: str, target: Path, missing_ok: bool = False) -> bool:
    if target.exists():
        print(f"have {target.name}")
        return True
    print(f"downloading {url}", flush=True)
    partial = target.with_suffix(target.suffix + ".part")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=USER_AGENT), timeout=120) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, length=1 << 20)
    except urllib.error.HTTPError as error:
        partial.unlink(missing_ok=True)
        if missing_ok and error.code == 404:
            return False
        raise
    partial.rename(target)
    return True


def _acs_summary_columns(year: int) -> dict[str, dict[str, str]]:
    """Variable → {block-group GEOID → value}, read from one summary file per ACS table; empty if the year is missing."""
    columns: dict[str, dict[str, str]] = {}
    for table in sorted({variable.split("_")[0] for variable in ACS_VARIABLES}):
        url = ACS_SUMMARY_URL.format(year=year, table=table.lower())
        print(f"reading {url}", flush=True)
        try:
            response = urllib.request.urlopen(urllib.request.Request(url, headers=USER_AGENT), timeout=300)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return {}
            raise
        with response:
            columns.update(_region_block_groups(line.decode() for line in response))
    return columns


def _region_block_groups(lines) -> dict[str, dict[str, str]]:
    header = next(lines).rstrip("\n").split("|")
    wanted = {index: _api_name(name) for index, name in enumerate(header) if _api_name(name) in ACS_VARIABLES}
    found: dict[str, dict[str, str]] = {name: {} for name in wanted.values()}
    for line in lines:
        if not line.startswith(BLOCK_GROUP_PREFIX):
            continue
        fields = line.rstrip("\n").split("|")
        geoid = fields[0].removeprefix(BLOCK_GROUP_PREFIX[: -len(STATE_FIPS)])
        if geoid[2:5] in COUNTY_FIPS:
            for index, name in wanted.items():
                found[name][geoid] = fields[index]
    return found


def _api_name(summary_name: str) -> str:
    """B19013_E001 (summary file) → B19013_001E (API)."""
    table, _, cell = summary_name.partition("_")
    return f"{table}_{cell[1:]}{cell[0]}" if cell[:1] in ("E", "M") else summary_name


def _write_acs(target: Path, columns: dict[str, dict[str, str]], year: int) -> None:
    geoids = sorted(next(iter(columns.values())))
    with target.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*ACS_VARIABLES, "state", "county", "tract", "block group", "acs_year"])
        for geoid in geoids:
            values = [columns.get(variable, {}).get(geoid, "") for variable in ACS_VARIABLES]
            writer.writerow([*values, geoid[:2], geoid[2:5], geoid[5:11], geoid[11:], year])
    print(f"saved {target.name} (ACS {year}, {len(geoids)} block groups)")


if __name__ == "__main__":
    main()
