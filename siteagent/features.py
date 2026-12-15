from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from .geo import EARTH_RADIUS_M
from .store import DataStore

CATCHMENT_RADIUS_M = 400.0
TRANSIT_DECAY_M = 400.0
SCALE_SAMPLE = 2000
SUM_COLUMNS = [
    "units", "workers", "office_workers", "coffee", "chain_coffee", "mall_units", "market_units",
    "street_vendors", "new_units", "transit", "n_cafe", "n_food", "n_bar", "n_grocery_big", "n_food_retail",
    "n_retail", "n_hotel", "n_culture", "n_higher_ed", "n_school", "n_health", "n_fitness_leisure", "n_office",
    "pobtot", "p_15ymas", "school_x", "p15_w", "vivpar_hab", "vph_autom", "vph_inter", "p_18a24",
]  # fmt: skip
FEATURE_LABELS = {
    "log_workers": "Daytime workers",
    "log_office": "Office workers",
    "log_residents": "Residents",
    "log_units": "Business density",
    "log_food": "Restaurants & food",
    "log_retail": "Retail shops",
    "log_coffee": "Coffee shops (rivals)",
    "log_mall": "Shopping-centre units",
    "log_market": "Public-market units",
    "log_hotel": "Hotels",
    "log_culture": "Museums, theatres, culture",
    "log_higher_ed": "Universities",
    "log_health": "Clinics & hospitals",
    "transit_n": "Metro / rail / BRT nodes",
    "schooling": "Avg. years of schooling",
    "car_share": "Households with a car",
    "internet_share": "Households with internet",
    "young_share": "Share aged 18-24",
    "vendor_share": "Street-vendor share",
    "new_share": "Businesses opened since 2024",
}
LOG_FEATURES = {
    "log_workers": ["workers"],
    "log_office": ["office_workers"],
    "log_residents": ["pobtot"],
    "log_units": ["units"],
    "log_food": ["n_food", "n_bar"],
    "log_retail": ["n_retail", "n_food_retail"],
    "log_coffee": ["coffee"],
    "log_mall": ["mall_units"],
    "log_market": ["market_units"],
    "log_hotel": ["n_hotel"],
    "log_culture": ["n_culture"],
    "log_higher_ed": ["n_higher_ed"],
    "log_health": ["n_health"],
}
RATIO_FEATURES = {
    "schooling": ("school_x", "p15_w"),
    "car_share": ("vph_autom", "vivpar_hab"),
    "internet_share": ("vph_inter", "vivpar_hab"),
    "young_share": ("p_18a24", "pobtot"),
    "vendor_share": ("street_vendors", "units"),
    "new_share": ("new_units", "units"),
}


def compute_features(catchment: pd.DataFrame, transit_decay_m: float = TRANSIT_DECAY_M) -> pd.DataFrame:
    features = pd.DataFrame(index=catchment.index)
    for name, columns in LOG_FEATURES.items():
        features[name] = np.log1p(np.clip(catchment[columns].sum(axis=1), 0, None))
    features["transit_n"] = np.exp(-catchment.transit_m / transit_decay_m)
    for name, (numerator, denominator) in RATIO_FEATURES.items():
        features[name] = catchment[numerator] / catchment[denominator].replace(0, np.nan)
    return features[list(FEATURE_LABELS)]


class CatchmentIndex:
    """Sums micro-cell layers within a radius, optionally removing one brand's own stores so a model never
    sees its label."""

    def __init__(self, store: DataStore):
        self.store = store
        self.radius = store.region.meters(CATCHMENT_RADIUS_M)
        self.transit_decay = store.region.meters(TRANSIT_DECAY_M)
        self.layers = store.micro[SUM_COLUMNS].to_numpy(np.float64)
        self.cell_position = {cell: i for i, cell in enumerate(store.micro.h10)}
        self.cell_tree = BallTree(np.radians(store.micro[["lat", "lon"]].to_numpy()), metric="haversine")
        transit = store.businesses[store.businesses.transit != ""]
        self.transit = transit[["lat", "lon", "name", "transit"]].reset_index(drop=True)
        self.transit_tree = BallTree(np.radians(self.transit[["lat", "lon"]].to_numpy()), metric="haversine")
        self._brand_layer_cache: dict[str, np.ndarray] = {}
        self._feature_scale: tuple[pd.Series, pd.Series] | None = None

    def catchment(self, lat, lon, radius: float | None = None, exclude_brand: str | None = None) -> pd.DataFrame:
        radius = radius or self.radius
        lat = np.atleast_1d(lat).astype(float)
        lon = np.atleast_1d(lon).astype(float)
        points = np.radians(np.c_[lat, lon])
        layers = self.layers - self._brand_layers(exclude_brand) if exclude_brand else self.layers
        neighbours = self.cell_tree.query_radius(points, r=radius / EARTH_RADIUS_M)
        sums = np.vstack([layers[cells].sum(0) if len(cells) else np.zeros(layers.shape[1]) for cells in neighbours])
        catchment = pd.DataFrame(sums, columns=SUM_COLUMNS)
        transit_distance, _ = self.transit_tree.query(points, k=1)
        catchment["transit_m"] = transit_distance[:, 0] * EARTH_RADIUS_M
        catchment["lat"], catchment["lon"] = lat, lon
        return catchment

    def features_at(self, lat, lon, radius: float | None = None, exclude_brand: str | None = None) -> pd.DataFrame:
        return self.features(self.catchment(lat, lon, radius, exclude_brand))

    def features(self, catchment: pd.DataFrame) -> pd.DataFrame:
        return compute_features(catchment, self.transit_decay)

    def nearest_transit(self, lat: float, lon: float, count: int = 3) -> list[dict]:
        distances, indices = self.transit_tree.query(np.radians([[lat, lon]]), k=count)
        return [
            dict(name=self.transit.name.iat[i].title(), kind=self.transit.transit.iat[i], m=int(d * EARTH_RADIUS_M))
            for d, i in zip(distances[0], indices[0])
        ]

    def city_feature_scale(self) -> tuple[pd.Series, pd.Series]:
        if self._feature_scale is None:
            active = self.store.micro[self.store.micro.units >= 3]
            sample = active.sample(min(SCALE_SAMPLE, len(active)), random_state=0)
            features = self.features_at(sample.lat.values, sample.lon.values)
            self._feature_scale = (features.median(), features.std().replace(0, 1))
        return self._feature_scale

    def _brand_layers(self, brand: str) -> np.ndarray:
        if brand not in self._brand_layer_cache:
            self._brand_layer_cache[brand] = self._build_brand_layers(brand)
        return self._brand_layer_cache[brand]

    def _build_brand_layers(self, brand: str) -> np.ndarray:
        layers = np.zeros_like(self.layers)
        stores = self.store.brand_stores(brand)
        positions = stores.h10.map(self.cell_position).dropna().astype(int)
        stores = stores.loc[positions.index]
        column = {name: i for i, name in enumerate(SUM_COLUMNS)}
        is_coffee = stores.coffee.values.astype(float)
        np.add.at(layers[:, column["units"]], positions.values, 1)
        np.add.at(layers[:, column["workers"]], positions.values, stores.workers.values)
        np.add.at(layers[:, column["coffee"]], positions.values, is_coffee)
        np.add.at(layers[:, column["chain_coffee"]], positions.values, is_coffee)
        for category in stores.category.unique():
            name = "n_" + category
            if name in column:
                in_category = (stores.category == category).values
                np.add.at(layers[:, column[name]], positions.values[in_category], 1)
        return layers
