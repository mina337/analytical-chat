from __future__ import annotations

import numpy as np
import pandas as pd

from .areas import Area, AreaResolver
from .brand_dna import BrandDNA
from .features import CatchmentIndex, compute_features
from .geo import clean_store_name, meters, spaced_indices
from .huff import MarketModel
from .profiles import SiteDescriber
from .store import DataStore

FACTORS = {
    "brand_fit": ("Brand DNA fit (learned)", 25),
    "net_capture": ("Net demand captured (Huff)", 25),
    "footfall": ("Footfall proxy (workers+residents+visitors)", 15),
    "affluence": ("Affluence (schooling, cars, internet)", 10),
    "transit": ("Transit access", 10),
    "anchors": ("Anchors (hotels, culture, universities, malls)", 10),
    "low_competition": ("Low direct competition", 5),
}
MAX_CANDIDATES = 600
COMPETITION_RADIUS_M = 300.0
MAX_COMPETITORS_FOR_COUNT = 20000
ROBUSTNESS_DRAWS = 400
DIRICHLET_CONCENTRATION = 30
ROBUST_THRESHOLD, FRAGILE_THRESHOLD = 0.6, 0.3
WHITESPACE_SPACING_M = 400.0
LOOKALIKE_SPACING_M = 300.0


class SiteRanker:
    def __init__(
        self,
        store: DataStore,
        areas: AreaResolver,
        catchments: CatchmentIndex,
        dna: BrandDNA,
        market: MarketModel,
        describer: SiteDescriber,
    ):
        self.store = store
        self.areas = areas
        self.catchments = catchments
        self.dna = dna
        self.market = market
        self.describer = describer
        self._city_standardized: np.ndarray | None = None

    def rank_sites(
        self, query: str, brand: str, k: int = 5, weights: dict | None = None, min_brand_m: float = 300.0, spacing_m: float = 250.0
    ) -> dict:
        area = self.areas.resolve(query)
        candidates = self.candidates(area)
        if not len(candidates):
            raise ValueError("No candidate cells with enough commercial activity in this area.")
        weight_vector = _normalized_weights(weights)
        catchment = self.catchments.catchment(candidates.lat.values, candidates.lon.values)
        features = compute_features(catchment)
        fit_probability, fit_percentile = self.dna.fit_score(brand, features)
        capture = self.market.capture(candidates.lat.values, candidates.lon.values, brand)
        distance_to_own = _distance_to_nearest(candidates, self.store.brand_stores(brand))
        competitors, codes = self.market.competitor_set(brand)
        competitors_nearby = _count_within(candidates, competitors, COMPETITION_RADIUS_M)
        factors = _factor_scores(fit_percentile, capture, catchment, features, competitors_nearby)
        points = factors.values * weight_vector[None]
        table = candidates[["h10", "lat", "lon", "colonia", "cp", "alcaldia"]].reset_index(drop=True).copy()
        table["score"] = points.sum(1)
        table["gate"] = np.where(distance_to_own < min_brand_m, f"within {min_brand_m:.0f} m of an existing {brand}", "")
        table["dist_own_m"] = distance_to_own
        table["fit_prob"] = fit_probability
        table["fit_pct"] = fit_percentile
        table = pd.concat(
            [
                table,
                capture.reset_index(drop=True),
                catchment[["workers", "pobtot", "coffee", "transit_m"]].reset_index(drop=True),
                pd.DataFrame(points, columns=["pts_" + factor for factor in FACTORS]),
            ],
            axis=1,
        )
        table["competitors_300m"] = competitors_nearby
        table["p_topk"] = 0.0
        eligible = table[table.gate == ""]
        table.loc[eligible.index, "p_topk"] = _stay_in_top_probability(
            eligible, factors.values[eligible.index], weight_vector, k, spacing_m
        )
        picks = self._top_picks(table[table.gate == ""], features, brand, k, spacing_m)
        return dict(
            area=area,
            brand=brand,
            weights=dict(zip(FACTORS, weight_vector.round(1))),
            candidates=table,
            picks=picks,
            n_candidates=len(table),
            n_gated=int((table.gate != "").sum()),
            competitor_codes=codes,
        )

    def find_whitespace(self, query: str, brand: str, k: int = 8, min_brand_m: float = 800.0) -> dict:
        """Places that look like the brand's winners (high DNA fit) but have no brand store nearby."""
        area = self.areas.resolve(query)
        candidates = self.candidates(area, min_units=3)
        _, fit_percentile = self.dna.fit_score(brand, self.catchments.features_at(candidates.lat.values, candidates.lon.values))
        distance_to_own = _distance_to_nearest(candidates, self.store.brand_stores(brand))
        table = (
            candidates[["h10", "lat", "lon", "colonia", "alcaldia", "cp"]]
            .reset_index(drop=True)
            .assign(fit_pct=fit_percentile, dist_own_m=distance_to_own)
        )
        table["whitespace"] = 0.6 * table.fit_pct + 0.4 * np.clip(table.dist_own_m / 2000, 0, 1)
        table = table[table.dist_own_m >= min_brand_m].sort_values("whitespace", ascending=False)
        return dict(area=area, brand=brand, sites=self._spaced_with_corners(table, k, WHITESPACE_SPACING_M))

    def lookalikes(self, brand: str, query: str, ref_lat: float | None = None, ref_lon: float | None = None, k: int = 8) -> dict:
        """Cells most similar to a reference site; default reference = the brand's most representative store
        (feature-space medoid), since without sales data no store can be called 'best'. Similarity = share of
        the city's commercial cells that are LESS similar to the reference."""
        median, spread = self.catchments.city_feature_scale()

        def standardize(features: pd.DataFrame) -> np.ndarray:
            return ((features.fillna(median) - median) / spread).to_numpy()

        if ref_lat is None:
            ref_lat, ref_lon, ref_name, reference = self._representative_store(brand, standardize)
        else:
            ref_name = f"{ref_lat:.5f},{ref_lon:.5f}"
            reference = standardize(self.catchments.features_at([ref_lat], [ref_lon]))[0]
        city_distances = np.sort(_euclidean(self._city_sample(standardize), reference))
        candidates = self.candidates(self.areas.resolve(query), min_units=3)
        distances = _euclidean(standardize(self.catchments.features_at(candidates.lat.values, candidates.lon.values)), reference)
        table = (
            candidates[["h10", "lat", "lon", "colonia", "alcaldia"]]
            .reset_index(drop=True)
            .assign(similarity=1 - np.searchsorted(city_distances, distances) / len(city_distances))
            .sort_values("similarity", ascending=False)
        )
        return dict(reference=ref_name, ref_lat=ref_lat, ref_lon=ref_lon, sites=self._spaced_with_corners(table, k, LOOKALIKE_SPACING_M))

    def candidates(self, area: Area, min_units: int = 4) -> pd.DataFrame:
        selected = area.micro[area.micro.units >= min_units]
        return selected.nlargest(MAX_CANDIDATES, "units") if len(selected) > MAX_CANDIDATES else selected

    def _top_picks(self, eligible: pd.DataFrame, features: pd.DataFrame, brand: str, k: int, spacing_m: float) -> pd.DataFrame:
        order = np.argsort(-eligible.score.values)
        chosen = spaced_indices(eligible.lat.values[order], eligible.lon.values[order], k, spacing_m)
        picks = eligible.iloc[order[chosen]].copy()
        picks["rank"] = range(1, len(picks) + 1)
        picks["corner"] = [self.describer.nearest_streets(lat, lon) for lat, lon in zip(picks.lat, picks.lon)]
        picks["robustness"] = picks.p_topk.map(_robustness_label)
        picks["confidence"] = [self.describer.data_confidence(lat, lon) for lat, lon in zip(picks.lat, picks.lon)]
        picks["drivers"] = [self.dna.explain(brand, features.iloc[i]) for i in picks.index]
        return picks

    def _spaced_with_corners(self, table: pd.DataFrame, k: int, spacing_m: float) -> pd.DataFrame:
        chosen = table.iloc[spaced_indices(table.lat.values, table.lon.values, k, spacing_m)].copy()
        chosen["corner"] = [self.describer.nearest_streets(lat, lon) for lat, lon in zip(chosen.lat, chosen.lon)]
        return chosen

    def _representative_store(self, brand: str, standardize):
        stores = self.store.brand_stores(brand)
        standardized = standardize(self.catchments.features_at(stores.lat.values, stores.lon.values, exclude_brand=brand))
        medoid = int(np.argmin(((standardized - np.median(standardized, 0)) ** 2).sum(1)))
        name = f"{clean_store_name(stores.name.iat[medoid])} (most representative {brand} store)"
        return stores.lat.iat[medoid], stores.lon.iat[medoid], name, standardized[medoid]

    def _city_sample(self, standardize) -> np.ndarray:
        if self._city_standardized is None:
            sample = self.store.micro[self.store.micro.units >= 3].sample(3000, random_state=1)
            self._city_standardized = standardize(self.catchments.features_at(sample.lat.values, sample.lon.values))
        return self._city_standardized


def _normalized_weights(weights: dict | None) -> np.ndarray:
    merged = {factor: default for factor, (_, default) in FACTORS.items()}
    if weights:
        merged.update({factor: float(value) for factor, value in weights.items() if factor in merged})
    vector = np.array([merged[factor] for factor in FACTORS])
    return vector / vector.sum() * 100


def _factor_scores(
    fit_percentile, capture: pd.DataFrame, catchment: pd.DataFrame, features: pd.DataFrame, competitors_nearby
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "brand_fit": fit_percentile,
            "net_capture": _min_max(pd.Series(capture.net.values)),
            "footfall": _min_max(np.log1p(catchment.workers + catchment.pobtot + 25 * catchment.n_hotel + 20 * catchment.n_culture)),
            "affluence": _min_max(_affluence_index(features).reset_index(drop=True)),
            "transit": np.exp(-catchment.transit_m.values / 400.0),
            "anchors": _min_max(np.log1p(catchment.n_hotel + catchment.n_culture + catchment.n_higher_ed + catchment.mall_units / 20)),
            "low_competition": 1 - _min_max(pd.Series(competitors_nearby, dtype=float)),
        }
    )


def _stay_in_top_probability(
    eligible: pd.DataFrame, factor_values: np.ndarray, weight_vector: np.ndarray, k: int, spacing_m: float
) -> np.ndarray:
    """Share of Dirichlet weight draws (centred on the user's weights) in which a site is still in the spaced top-k."""
    generator = np.random.default_rng(7)
    alpha = weight_vector / weight_vector.sum() * DIRICHLET_CONCENTRATION + 0.5
    draws = generator.dirichlet(alpha, ROBUSTNESS_DRAWS) * 100
    simulated_scores = factor_values @ draws.T
    hits = np.zeros(len(eligible))
    for draw in range(ROBUSTNESS_DRAWS):
        order = np.argsort(-simulated_scores[:, draw])
        chosen = spaced_indices(eligible.lat.values[order], eligible.lon.values[order], k, spacing_m)
        hits[order[chosen]] += 1
    return hits / ROBUSTNESS_DRAWS


def _affluence_index(features: pd.DataFrame) -> pd.Series:
    affluence = pd.concat([features.schooling, features.car_share, features.internet_share], axis=1)
    return ((affluence - affluence.mean()) / affluence.std()).mean(1).fillna(0)


def _min_max(values):
    if values.max() > values.min():
        return (values - values.min()) / (values.max() - values.min())
    return values * 0 + 0.5


def _distance_to_nearest(points: pd.DataFrame, stores: pd.DataFrame) -> np.ndarray:
    if not len(stores):
        return np.full(len(points), 9e9)
    return meters(points.lat.values[:, None], points.lon.values[:, None], stores.lat.values[None], stores.lon.values[None]).min(1)


def _count_within(points: pd.DataFrame, others: pd.DataFrame, radius: float) -> np.ndarray:
    if len(others) >= MAX_COMPETITORS_FOR_COUNT:
        return np.zeros(len(points))
    distance = meters(points.lat.values[:, None], points.lon.values[:, None], others.lat.values[None], others.lon.values[None])
    return (distance <= radius).sum(1)


def _euclidean(matrix: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return np.sqrt(((matrix - reference) ** 2).sum(1))


def _robustness_label(probability: float) -> str:
    if probability >= ROBUST_THRESHOLD:
        return "robust"
    return "fragile" if probability < FRAGILE_THRESHOLD else "moderate"
