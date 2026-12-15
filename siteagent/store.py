from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .region import AreaColumns, Region, load_region

pa.set_memory_pool(pa.system_memory_pool())

BUSINESS_COLUMNS = [
    "id", "name", "code", "activity", "category", "brand", "coffee", "transit", "workers", "street", "neighbourhood",
    "district", "postal_code", "center_type", "center_name", "unit_type", "year", "lat", "lon", "h9", "h10",
]  # fmt: skip
REPEATED_TEXT_COLUMNS = [
    "code", "activity", "category", "brand", "transit", "street", "neighbourhood", "district", "postal_code", "center_type",
    "center_name", "unit_type", "h9", "h10",
]  # fmt: skip


@dataclass
class DataStore:
    directory: Path
    region: Region
    micro: pd.DataFrame
    businesses: pd.DataFrame
    blocks: pd.DataFrame
    sites: pd.DataFrame | None = None
    infrastructure: pd.DataFrame | None = None

    @classmethod
    def load(cls, directory: Path | str | None = None, region: Region | None = None) -> DataStore:
        """The region's store; `directory` overrides where it is read from."""
        region = region or load_region()
        directory = Path(directory) if directory else region.store_dir
        micro = pd.read_parquet(directory / "micro.parquet")
        inside_region = micro.lat.between(*region.lat_range) & micro.lon.between(*region.lon_range)
        columns = store_columns(BUSINESS_COLUMNS, region.areas)
        repeated = store_columns(REPEATED_TEXT_COLUMNS, region.areas)
        return cls(
            directory=directory,
            region=region,
            micro=micro[inside_region].reset_index(drop=True),
            businesses=_read_compact(directory / "businesses.parquet", columns, repeated),
            blocks=pd.read_parquet(directory / "blocks.parquet"),
            sites=_read_optional(directory / "sites.parquet"),
            infrastructure=_read_optional(directory / "infrastructure.parquet"),
        )

    @property
    def areas(self) -> AreaColumns:
        return self.region.areas

    @property
    def models_dir(self) -> Path:
        return self.directory / "models"

    def brand_store_counts(self) -> pd.Series:
        return counts(self.businesses[self.businesses.brand != ""].brand)

    def brand_stores(self, brand: str) -> pd.DataFrame:
        return self.businesses[self.businesses.brand == brand]

    def businesses_near(self, lat: float, lon: float, degrees: float) -> pd.DataFrame:
        frame = self.businesses
        return frame[(abs(frame.lat - lat) < degrees) & (abs(frame.lon - lon) < degrees)]


def store_columns(generic: list[str], areas: AreaColumns) -> list[str]:
    """Generic area roles (district, neighbourhood, postal_code) renamed to the region's own column names."""
    names = {"district": areas.district, "neighbourhood": areas.neighbourhood, "postal_code": areas.postal_code}
    return [names.get(column, column) for column in generic]


def counts(values: pd.Series, normalize: bool = False) -> pd.Series:
    """value_counts on the plain text, so categorical columns don't add zero-count rows or reorder ties."""
    return values.astype("str").value_counts(normalize=normalize)


def _read_optional(path: Path) -> pd.DataFrame | None:
    """The site grid and infrastructure exist only for regions with infrastructure data."""
    return pd.read_parquet(path) if path.exists() else None


def _read_compact(path: Path, columns: list[str], repeated: list[str]) -> pd.DataFrame:
    """Repeated text is loaded as categories (about 6x smaller); Arrow's freed buffers go back to the OS."""
    frame = pq.read_table(path, columns=columns, read_dictionary=repeated).to_pandas()
    pa.default_memory_pool().release_unused()
    return frame
