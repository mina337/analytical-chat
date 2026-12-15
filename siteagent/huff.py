from __future__ import annotations

import numpy as np
import pandas as pd

from .geo import clean_store_name, meters
from .store import DataStore, counts

DISTANCE_DECAY = 2.0
MAX_TRIP_M = 1200.0
MIN_DISTANCE_M = 50.0
OWN_BRAND_ATTRACTION = 3.0
OTHER_CHAIN_ATTRACTION = 2.0
INDEPENDENT_ATTRACTION = 1.0
COMPETITOR_CODE_COVERAGE = 0.85
CAPTURE_MARGIN_LAT, CAPTURE_MARGIN_LON = 0.012, 0.013
WHAT_IF_RADIUS_M = 1500.0
CELLS_PER_CHUNK = 500
WHAT_IF_MARGIN_LAT, WHAT_IF_MARGIN_LON = 0.02, 0.022
WHAT_IF_STORE_MARGIN_LAT, WHAT_IF_STORE_MARGIN_LON = 0.01, 0.011


class MarketModel:
    """Huff gravity model: each demand cell splits its spend across stores by attraction / distance²."""

    def __init__(self, store: DataStore):
        self.store = store
        region = store.region
        self.max_trip = region.meters(MAX_TRIP_M)
        self.min_distance = region.meters(MIN_DISTANCE_M)
        self.what_if_radius = region.meters(WHAT_IF_RADIUS_M)
        self.capture_margin = (region.lat_degrees(CAPTURE_MARGIN_LAT), region.lon_degrees(CAPTURE_MARGIN_LON))
        self.what_if_margin = (region.lat_degrees(WHAT_IF_MARGIN_LAT), region.lon_degrees(WHAT_IF_MARGIN_LON))
        self.store_margin = (region.lat_degrees(WHAT_IF_STORE_MARGIN_LAT), region.lon_degrees(WHAT_IF_STORE_MARGIN_LON))

    def capture(self, candidate_lat, candidate_lon, brand: str, new_attraction: float = OWN_BRAND_ATTRACTION) -> pd.DataFrame:
        candidate_lat, candidate_lon = np.atleast_1d(candidate_lat), np.atleast_1d(candidate_lon)
        competitors, _ = self.competitor_set(brand)
        margin_lat, margin_lon = self.capture_margin
        lat_range = (candidate_lat.min() - margin_lat, candidate_lat.max() + margin_lat)
        lon_range = (candidate_lon.min() - margin_lon, candidate_lon.max() + margin_lon)
        cells = self._micro_in(lat_range, lon_range)
        demand = self.demand(cells)
        nearby = competitors[
            competitors.lat.between(lat_range[0] - margin_lat, lat_range[1] + margin_lat)
            & competitors.lon.between(lon_range[0] - margin_lon, lon_range[1] + margin_lon)
        ]
        captured, cannibalised = np.zeros(len(candidate_lat)), np.zeros(len(candidate_lat))
        for start in range(0, len(cells), CELLS_PER_CHUNK):
            chunk = slice(start, start + CELLS_PER_CHUNK)
            won, taken = self._capture_chunk(cells.iloc[chunk], demand[chunk], nearby, candidate_lat, candidate_lon, new_attraction)
            captured += won
            cannibalised += taken
        return pd.DataFrame(
            {
                "captured": captured,
                "cannibalised": cannibalised,
                "net": captured - cannibalised,
                "cannib_ratio": np.where(captured > 0, cannibalised / captured, 0),
            }
        )

    def simulate_opening(
        self, lat: float, lon: float, brand: str, who: str = "competitor", attraction: float = OTHER_CHAIN_ATTRACTION
    ) -> dict:
        competitors, _ = self.competitor_set(brand)
        own_nearby = competitors[competitors.own & (meters(lat, lon, competitors.lat, competitors.lon) <= self.what_if_radius)]
        if not len(own_nearby):
            return dict(impact=[], note=f"No {brand} store within {self.what_if_radius / 1000:.1f} km.")
        (margin_lat, margin_lon), (store_lat, store_lon) = self.what_if_margin, self.store_margin
        lat_range = (lat - margin_lat, lat + margin_lat)
        lon_range = (lon - margin_lon, lon + margin_lon)
        cells = self._micro_in(lat_range, lon_range)
        demand = self.demand(cells)
        stores = competitors[
            competitors.lat.between(lat_range[0] - store_lat, lat_range[1] + store_lat)
            & competitors.lon.between(lon_range[0] - store_lon, lon_range[1] + store_lon)
        ]
        newcomer = pd.DataFrame(
            [
                dict(
                    lat=lat,
                    lon=lon,
                    attr=OWN_BRAND_ATTRACTION if who == "brand" else attraction,
                    own=who == "brand",
                    name="NEW",
                    brand=brand if who == "brand" else "",
                )
            ]
        )
        before = pd.Series(self._store_demand(cells, demand, stores), index=stores.index)
        after = pd.Series(self._store_demand(cells, demand, pd.concat([stores, newcomer]))[:-1], index=stores.index)
        impact = [_store_impact(row, lat, lon, before[i], after[i]) for i, row in own_nearby.iterrows() if i in before.index]
        impact.sort(key=lambda item: item["change_pct"])
        total_before = max(sum(item["demand_before"] for item in impact), 1)
        total_change = sum(item["demand_after"] - item["demand_before"] for item in impact)
        return dict(impact=impact, total_change_pct=round(total_change / total_before * 100, 1))

    def competitor_set(self, brand: str) -> tuple[pd.DataFrame, list[str]]:
        """Rivals = establishments in the activity codes covering 85% of the brand's own stores."""
        businesses = self.store.businesses
        code_share = counts(self.store.brand_stores(brand).code, normalize=True).cumsum()
        codes = list(code_share[code_share.shift(fill_value=0) < COMPETITOR_CODE_COVERAGE].index)
        competitors = businesses[businesses.code.isin(codes)]
        if "722515" in codes:
            competitors = competitors[(competitors.code != "722515") | competitors.coffee]
        attraction = np.where(
            competitors.brand == brand,
            OWN_BRAND_ATTRACTION,
            np.where(competitors.brand != "", OTHER_CHAIN_ATTRACTION, INDEPENDENT_ATTRACTION),
        )
        return competitors.assign(attr=attraction, own=competitors.brand == brand), codes

    def demand(self, cells: pd.DataFrame) -> np.ndarray:
        region = self.store.region
        return demand_of(cells, region.schooling_baseline, region.schooling_fallback)

    def _micro_in(self, lat_range, lon_range) -> pd.DataFrame:
        micro = self.store.micro
        return micro[micro.lat.between(*lat_range) & micro.lon.between(*lon_range)]

    def _capture_chunk(
        self, cells: pd.DataFrame, demand: np.ndarray, stores: pd.DataFrame, candidate_lat, candidate_lon, new_attraction: float
    ):
        """Demand a set of cells sends to each candidate, and the part of it taken from the brand's own stores.
        Processed in chunks of cells so memory stays flat for whole-district questions."""
        pull = self._pull(cells, stores.lat.values, stores.lon.values) * stores.attr.values[None]
        total_pull, own_pull = pull.sum(1), pull[:, stores.own.values].sum(1)
        new_pull = self._pull(cells, candidate_lat, candidate_lon) * new_attraction
        pull_after = total_pull[:, None] + new_pull
        share_new = _safe_divide(new_pull, pull_after)
        own_share_before = np.where(total_pull > 0, own_pull / np.where(total_pull > 0, total_pull, 1), 0)
        own_share_after = _safe_divide(np.broadcast_to(own_pull[:, None], pull_after.shape), pull_after)
        captured = (demand[:, None] * share_new).sum(0)
        cannibalised = (demand[:, None] * (own_share_before[:, None] - own_share_after)).sum(0)
        return captured, cannibalised

    def _pull(self, cells: pd.DataFrame, store_lat, store_lon) -> np.ndarray:
        """Attraction-free pull: (distance in km)^-decay inside the region's longest trip, zero beyond.
        Distances are in units of the region's scale, so a scaled-up region keeps the same shares."""
        distance = meters(cells.lat.values[:, None], cells.lon.values[:, None], np.asarray(store_lat)[None], np.asarray(store_lon)[None])
        scaled_km = np.maximum(distance, self.min_distance) / self.store.region.meters(1000.0)
        return np.where(distance <= self.max_trip, scaled_km**-DISTANCE_DECAY, 0)

    def _store_demand(self, cells: pd.DataFrame, demand: np.ndarray, stores: pd.DataFrame) -> np.ndarray:
        pull = self._pull(cells, stores.lat.values, stores.lon.values) * stores.attr.values[None]
        return (demand[:, None] * pull / np.maximum(pull.sum(1, keepdims=True), 1e-9)).sum(0)


def demand_of(cells: pd.DataFrame, schooling_baseline: float = 11.0, schooling_fallback: float = 10.5) -> np.ndarray:
    """Person-equivalents (residents, 0.7 x workers, visitors) scaled by a schooling-based spend index."""
    schooling = (cells.school_x / cells.p15_w.replace(0, np.nan)).fillna(schooling_fallback)
    spend_index = np.clip(schooling / schooling_baseline, 0.6, 1.6)
    visitors = 25 * cells.n_hotel + 20 * cells.n_culture + 30 * cells.n_higher_ed + 0.3 * cells.mall_units
    return ((cells.pobtot + 0.7 * cells.workers + visitors) * spend_index).to_numpy(float)


def _store_impact(row: pd.Series, lat: float, lon: float, before: float, after: float) -> dict:
    return dict(
        store=clean_store_name(row["name"]),
        street=str(row.get("street", "")).title(),
        distance_m=int(meters(lat, lon, row.lat, row.lon)),
        demand_before=round(float(before)),
        demand_after=round(float(after)),
        change_pct=round(float((after / before - 1) * 100), 1) if before > 0 else 0.0,
        lat=row.lat,
        lon=row.lon,
    )


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator > 0)
