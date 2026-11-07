from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DEFAULT_STORE_DIR = Path(__file__).resolve().parent.parent / "data" / "store"
CDMX_LAT_RANGE = (19.0, 19.65)
CDMX_LON_RANGE = (-99.4, -98.9)
BUSINESS_COLUMNS = [
    "id", "name", "code", "activity", "category", "brand", "coffee", "transit", "workers", "street", "colonia",
    "alcaldia", "cp", "center_type", "center_name", "unit_type", "year", "lat", "lon", "h9", "h10",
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
            businesses=pd.read_parquet(directory / "businesses.parquet", columns=BUSINESS_COLUMNS),
            blocks=pd.read_parquet(directory / "blocks.parquet"),
        )

    @property
    def models_dir(self) -> Path:
        return self.directory / "models"

    def brand_store_counts(self) -> pd.Series:
        return self.businesses[self.businesses.brand != ""].brand.value_counts()

    def brand_stores(self, brand: str) -> pd.DataFrame:
        return self.businesses[self.businesses.brand == brand]

    def businesses_near(self, lat: float, lon: float, degrees: float) -> pd.DataFrame:
        frame = self.businesses
        return frame[(abs(frame.lat - lat) < degrees) & (abs(frame.lon - lon) < degrees)]
