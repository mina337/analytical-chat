from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_STORE_DIR = Path(__file__).resolve().parent.parent / "data" / "store"
CDMX_LAT_RANGE = (19.0, 19.65)
CDMX_LON_RANGE = (-99.4, -98.9)
pa.set_memory_pool(pa.system_memory_pool())

BUSINESS_COLUMNS = [
    "id", "name", "code", "activity", "category", "brand", "coffee", "transit", "workers", "street", "colonia",
    "alcaldia", "cp", "center_type", "center_name", "unit_type", "year", "lat", "lon", "h9", "h10",
]  # fmt: skip
REPEATED_TEXT_COLUMNS = [
    "code", "activity", "category", "brand", "transit", "street", "colonia", "alcaldia", "cp", "center_type",
    "center_name", "unit_type", "h9", "h10",
]  # fmt: skip


@dataclass
class DataStore:
    directory: Path
    micro: pd.DataFrame
    businesses: pd.DataFrame
    blocks: pd.DataFrame

    @classmethod
    def load(cls, directory: Path | str = DEFAULT_STORE_DIR) -> DataStore:
        directory = Path(directory)
        micro = pd.read_parquet(directory / "micro.parquet")
        inside_city = micro.lat.between(*CDMX_LAT_RANGE) & micro.lon.between(*CDMX_LON_RANGE)
        return cls(
            directory=directory,
            micro=micro[inside_city].reset_index(drop=True),
            businesses=_read_compact(directory / "businesses.parquet", BUSINESS_COLUMNS, REPEATED_TEXT_COLUMNS),
            blocks=pd.read_parquet(directory / "blocks.parquet"),
        )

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


def counts(values: pd.Series, normalize: bool = False) -> pd.Series:
    """value_counts on the plain text, so categorical columns don't add zero-count rows or reorder ties."""
    return values.astype("str").value_counts(normalize=normalize)


def _read_compact(path: Path, columns: list[str], repeated: list[str]) -> pd.DataFrame:
    """Repeated text is loaded as categories (about 6x smaller); Arrow's freed buffers go back to the OS."""
    frame = pq.read_table(path, columns=columns, read_dictionary=repeated).to_pandas()
    pa.default_memory_pool().release_unused()
    return frame
