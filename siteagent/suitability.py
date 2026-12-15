"""Site suitability for the non-retail use cases (warehouses, data centers) on the shared site grid.

Every use case is the same machine with different settings (usecases/<key>.toml):
  * Criteria   each scored 0–1 against the whole region (percentile, or distance decay for 'near'), then weighted
  * Gates      hard rules a site must pass (flood zone, distance to power or freeway, density)
  * Pattern    a learned fit to where such sites already are, used as one criterion
  * Robustness probability a pick stays in the spaced top-k when the weights are uncertain
"""

from __future__ import annotations

import h3
import numpy as np
import pandas as pd

from .areas import Area, AreaResolver
from .build_sites import HIGH_VOLTAGE_KV, SITE_RESOLUTION
from .geo import meters, spaced_indices
from .ranking import robustness_label, stay_in_top_probability
from .site_patterns import SitePatterns
from .store import DataStore
from .usecases import UseCase, use_case

MARKET_FIT = "market_fit"
RADIUS_MARGIN_M = 500.0
LANDMARKS_SHOWN = 1
ROBUSTNESS_CANDIDATES = 600
UNNAMED_PLACE = "unincorporated"
NO_SITE_GRID = "Warehouse and data-center use cases need the site grid, which is built for regions with infrastructure data."


class SiteSuitability:
    def __init__(self, store: DataStore, areas: AreaResolver):
        if store.sites is None:
            raise ValueError(NO_SITE_GRID)
        self.store = store
        self.areas = areas
        self.patterns = SitePatterns(store)
        self.grid = store.sites
        self.infrastructure = store.infrastructure
        self._sorted_features: dict[str, np.ndarray] = {}
        self._region_scores: dict[str, np.ndarray] = {}

    def use_case(self, case_key: str) -> UseCase:
        return use_case(case_key, self.store.region.key)

    def place_name(self, site: pd.Series) -> str:
        """Where a hexagon is, in the region's words: "Plano, Collin County (ZIP 75024)", "Roma Norte, Cuauhtémoc (CP 06700)"."""
        columns = self.store.areas
        neighbourhood = site[columns.neighbourhood] or UNNAMED_PLACE
        neighbourhood = neighbourhood.title() if neighbourhood.isupper() else neighbourhood
        return self.store.region.site_place.format(
            neighbourhood=neighbourhood, district=site[columns.district], postal_code=site[columns.postal_code]
        )

    def rank(self, case_key: str, area_query: str, k: int = 5, weights: dict | None = None) -> dict:
        case = self.use_case(case_key)
        area = self.areas.resolve(area_query)
        sites = self._scored(case, self.sites_in(area), weights)
        eligible = sites[sites.passes_gates].sort_values("score", ascending=False).reset_index(drop=True)
        picks = self._top_picks(case, eligible, k, weights)
        return dict(
            use_case=case,
            area=area,
            weights=_normalized(case, weights),
            candidates=sites,
            n_candidates=len(sites),
            n_gated=int((~sites.passes_gates).sum()),
            gate_failures={gate.label: int((~sites[f"gate_{gate.feature}"]).sum()) for gate in case.gates},
            picks=picks,
        )

    def explain(self, lat: float, lon: float, case_key: str) -> dict:
        case = self.use_case(case_key)
        site = self._scored(case, self._site_at(lat, lon), None).iloc[0]
        return dict(
            use_case=case,
            site=site,
            gates=[
                dict(rule=gate.label, value=_number(site[gate.feature]), passes=bool(site[f"gate_{gate.feature}"])) for gate in case.gates
            ],
            landmarks=self.landmarks_near(lat, lon, case),
        )

    def compare(self, points: list[tuple[float, float]], case_key: str) -> dict:
        explained = [self.explain(lat, lon, case_key) for lat, lon in points]
        distances = [
            dict(a=i + 1, b=j + 1, km=round(float(meters(*points[i], *points[j])) / 1000, 1))
            for i in range(len(points))
            for j in range(i + 1, len(points))
        ]
        return dict(use_case=self.use_case(case_key), sites=explained, distances=distances)

    def criteria(self, case_key: str) -> dict:
        case = self.use_case(case_key)
        return dict(use_case=case, weights=_normalized(case, None), pattern=self.patterns.model(case.pattern) if case.pattern else None)

    def region_score_percentile(self, case: UseCase, score: float) -> float:
        """Share of the region's hexagons scoring lower with the default weights."""
        if case.key not in self._region_scores:
            self._region_scores[case.key] = np.sort(self._scored(case, self.grid, None).score.to_numpy())
        scores = self._region_scores[case.key]
        return float(np.searchsorted(scores, score) / len(scores))

    def sites_in(self, area: Area) -> pd.DataFrame:
        """The grid hexagons of a resolved area: by county, city or ZIP column, else around the area's cells."""
        grid, columns = self.grid, self.store.areas
        if area.kind == "city":
            return grid
        if area.kind == "district":
            return grid[grid[columns.district] == area.name]
        if area.kind == "postal_code":
            return grid[grid[columns.postal_code] == area.name.split()[-1]]
        if area.kind == "neighbourhood":
            return grid[grid[columns.neighbourhood].isin(set(area.micro[columns.neighbourhood]))]
        lat, lon = area.center()
        radius = float(meters(lat, lon, area.micro.lat, area.micro.lon).max()) + RADIUS_MARGIN_M
        return grid[meters(lat, lon, grid.lat, grid.lon) <= radius]

    def landmarks_near(self, lat: float, lon: float, case: UseCase) -> list[dict]:
        """The nearest named landmark of each kind the use case cares about (freeway exit, substation…)."""
        found = []
        for kind in case.landmarks:
            points = self.infrastructure[self.infrastructure.kind == kind]
            if kind == "substation":
                points = points[points.kv >= HIGH_VOLTAGE_KV]
            if not len(points):
                continue
            distance = meters(lat, lon, points.lat.to_numpy(), points.lon.to_numpy())
            for index in np.argsort(distance)[:LANDMARKS_SHOWN]:
                point = points.iloc[index]
                found.append(
                    dict(kind=kind, name=point["name"] or "(unnamed)", km=round(float(distance[index]) / 1000, 1), **_voltage(point))
                )
        return found

    def _scored(self, case: UseCase, sites: pd.DataFrame, weights: dict | None) -> pd.DataFrame:
        sites = sites.copy()
        if case.pattern:
            sites[MARKET_FIT] = self.patterns.fit_percentile(case.pattern)[sites.index]
        weight_vector = np.array(list(_normalized(case, weights).values()))
        for criterion in case.criteria:
            sites[f"value_{criterion.key}"] = self._criterion_value(criterion, sites)
            sites[f"pts_{criterion.key}"] = sites[f"value_{criterion.key}"] * weight_vector[case.criteria.index(criterion)]
        sites["score"] = sites[[f"pts_{criterion.key}" for criterion in case.criteria]].sum(axis=1)
        for gate in case.gates:
            sites[f"gate_{gate.feature}"] = sites[gate.feature].fillna(np.inf) <= gate.max
        sites["passes_gates"] = sites[[f"gate_{gate.feature}" for gate in case.gates]].all(axis=1) if case.gates else True
        return sites

    def _criterion_value(self, criterion, sites: pd.DataFrame) -> np.ndarray:
        values = sites[criterion.feature].to_numpy(dtype=float)
        if criterion.direction == "near":
            return np.exp(-np.nan_to_num(values, nan=np.inf) / criterion.scale_km)
        percentile = self._region_percentile(criterion.feature, values)
        return percentile if criterion.direction == "higher" else 1 - percentile

    def _region_percentile(self, feature: str, values: np.ndarray) -> np.ndarray:
        """Share of the whole region's hexagons with a lower value, so scores compare across areas."""
        if feature == MARKET_FIT:
            return values
        if feature not in self._sorted_features:
            self._sorted_features[feature] = np.sort(self.grid[feature].dropna().to_numpy(dtype=float))
        region = self._sorted_features[feature]
        return np.searchsorted(region, np.nan_to_num(values, nan=np.nanmedian(region)), side="left") / max(len(region), 1)

    def _top_picks(self, case: UseCase, eligible: pd.DataFrame, k: int, weights: dict | None) -> pd.DataFrame:
        spacing_m = case.spacing_km * 1000
        chosen = spaced_indices(eligible.lat.to_numpy(), eligible.lon.to_numpy(), k, spacing_m)
        picks = eligible.iloc[chosen].copy()
        if not len(picks):
            return picks
        contenders = eligible.head(max(ROBUSTNESS_CANDIDATES, max(chosen) + 1))
        values = contenders[[f"value_{criterion.key}" for criterion in case.criteria]].to_numpy()
        weight_vector = np.array(list(_normalized(case, weights).values()))
        picks["p_topk"] = stay_in_top_probability(contenders, values, weight_vector, k, spacing_m)[chosen]
        picks["robustness"] = picks.p_topk.map(robustness_label)
        picks["rank"] = range(1, len(picks) + 1)
        return picks.reset_index(drop=True)

    def _site_at(self, lat: float, lon: float) -> pd.DataFrame:
        cell = h3.latlng_to_cell(lat, lon, SITE_RESOLUTION)
        found = self.grid[self.grid.h8 == cell]
        if not len(found):
            raise ValueError(f"{lat},{lon} is outside the {self.store.region.short_name} site grid.")
        return found


def _normalized(case: UseCase, weights: dict | None) -> dict[str, float]:
    merged = case.default_weights()
    if weights:
        merged.update({key: float(value) for key, value in weights.items() if key in merged})
    total = sum(merged.values()) or 1.0
    return {key: value / total * 100 for key, value in merged.items()}


def _voltage(point: pd.Series) -> dict:
    return {"kv": int(point["kv"])} if point["kv"] else {}


def _number(value) -> float:
    return round(float(value), 2)
