"""Site-selection engine: one facade over the data store and the analysis components.

What goes beyond rank-by-weights (retail):
  * Brand DNA     learned from all of a brand's stores region-wide, spatially cross-validated by district
  * Huff capture  demand won by a new site and how much of it is cannibalised from the brand's own stores
  * Robustness    probability a site stays in the top-k when the weights are uncertain
  * What-if       impact of a competitor (or the brand) opening anywhere

Where the region has a site grid, `suitability` ranks warehouse and data-center sites on it (see suitability.py).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .areas import Area, AreaResolver
from .brand_dna import BrandDNA
from .features import CatchmentIndex
from .huff import MarketModel
from .memory import release_memory
from .profiles import SiteDescriber
from .ranking import SiteRanker
from .region import Region
from .store import DataStore
from .suitability import SiteSuitability


class Engine:
    def __init__(self, store_dir: Path | str | None = None, region: Region | None = None):
        self.store = DataStore.load(store_dir, region)
        self.areas = AreaResolver(self.store)
        self.catchments = CatchmentIndex(self.store)
        self.dna = BrandDNA(self.store, self.catchments)
        self.market = MarketModel(self.store)
        self.describer = SiteDescriber(self.store, self.areas, self.catchments, self.dna, self.market)
        self.ranker = SiteRanker(self.store, self.areas, self.catchments, self.dna, self.market, self.describer)
        self.brands = sorted(self.store.brand_store_counts().index)
        self.region = self.store.region
        self.suitability = SiteSuitability(self.store, self.areas) if self.store.sites is not None else None
        release_memory()

    @property
    def businesses(self) -> pd.DataFrame:
        return self.store.businesses

    @property
    def micro(self) -> pd.DataFrame:
        return self.store.micro

    @property
    def blocks(self) -> pd.DataFrame:
        return self.store.blocks

    @property
    def store_dir(self) -> Path:
        return self.store.directory

    def resolve_area(self, query: str) -> Area:
        return self.areas.resolve(query)

    def area_profile(self, query: str) -> dict:
        return self.describer.area_profile(query)

    def profile_site(self, lat: float, lon: float, brand: str | None = None) -> dict:
        return self.describer.profile_site(lat, lon, brand)

    def compare_sites(self, points: list[tuple[float, float]], brand: str) -> dict:
        return self.describer.compare_sites(points, brand)

    def rank_sites(self, query: str, brand: str, **options) -> dict:
        return self.ranker.rank_sites(query, brand, **options)

    def find_whitespace(self, query: str, brand: str, k: int = 8, min_brand_m: float | None = None) -> dict:
        return self.ranker.find_whitespace(query, brand, k, min_brand_m)

    def lookalikes(self, brand: str, query: str, ref_lat=None, ref_lon=None, k: int = 8) -> dict:
        return self.ranker.lookalikes(brand, query, ref_lat, ref_lon, k)

    def brand_model(self, brand: str) -> dict:
        return self.dna.model(brand)

    def market_capture(self, lat, lon, brand: str) -> pd.DataFrame:
        return self.market.capture(lat, lon, brand)

    def simulate_opening(self, lat: float, lon: float, brand: str, who: str = "competitor") -> dict:
        return self.market.simulate_opening(lat, lon, brand, who)

    def competitor_set(self, brand: str):
        return self.market.competitor_set(brand)

    def brand_store_counts(self) -> pd.Series:
        return self.store.brand_store_counts()
