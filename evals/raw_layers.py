"""Ground truth read straight from the raw downloads, never through the site-grid build it checks."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import shapely

HIGH_VOLTAGE_KV = 138
INFRASTRUCTURE_FILE = "overture_infrastructure.parquet"


def substations(folder: Path, minimum_kv: float = HIGH_VOLTAGE_KV) -> pd.DataFrame:
    """Overture substations at or above the voltage, as points (OSM voltage tags in volts)."""
    table = pq.read_table(folder / INFRASTRUCTURE_FILE, columns=["class", "source_tags", "geometry"]).to_pandas()
    table = table[table["class"] == "substation"]
    kilovolts = table.source_tags.map(
        lambda pairs: max((float(value) for value in re.findall(r"\d+", dict(pairs or []).get("voltage", ""))), default=0) / 1000
    )
    centres = shapely.centroid(shapely.from_wkb(table.geometry[kilovolts >= minimum_kv].to_numpy()))
    return pd.DataFrame({"lat": shapely.get_y(centres), "lon": shapely.get_x(centres)})


def freeway_exits(folder: Path) -> pd.DataFrame:
    table = pq.read_table(folder / INFRASTRUCTURE_FILE, columns=["class", "geometry"]).to_pandas()
    points = shapely.from_wkb(table.geometry[table["class"] == "motorway_junction"].to_numpy())
    return pd.DataFrame({"lat": shapely.get_y(points), "lon": shapely.get_x(points)})
