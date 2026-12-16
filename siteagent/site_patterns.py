"""Learned market patterns: where warehouses and data centers already are, the site-grid counterpart of Brand DNA.
Each pattern labels the hexagons that already host such sites (warehouse jobs from LODES or DENUE; known data
centers), learns them from the other layers, and is validated by leaving one county or alcaldía out at a time.
Features that restate the label (warehouse jobs nearby, data centers nearby) are left out, so the pattern says
*what kind of place* hosts them, not *that* it does."""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .brand_dna import DATA_SIZE, data_size, gradient_boosting, load_if_fresh, logistic, spatial_cross_validation
from .store import DataStore

MIN_POSITIVE_CELLS = 15
FEATURE_LABELS = {
    "households_20min": "Households within a 20-min drive",
    "logistics_workers_30min": "Logistics workers within 30 min",
    "residents_per_km2": "Residents per km²",
    "km_to_interchange": "Km to a freeway exit",
    "km_to_intermodal": "Km to a rail intermodal terminal",
    "km_to_airport": "Km to a commercial airport",
    "km_to_substation": "Km to a ≥138 kV substation",
    "km_to_transmission": "Km to a ≥138 kV line",
    "km_to_exchange": "Km to an internet exchange facility",
    "industrial_share": "Industrial land share",
    "flood_share": "Flood-zone share",
    "flood_frequency": "Riverine flood frequency",
    "storm_frequency": "Tornado/hail/wind frequency",
    "ground_zone": "Geotechnical zone (1 firm hills – 3 soft lakebed)",
    "subsidence_cm_per_year": "Ground subsidence (cm/year)",
}

# Where a region measures a layer differently, its own words for it.
FEATURE_LABELS_IN_REGION = {
    "cdmx": {
        "logistics_workers_30min": "Employed residents within 30 min",
        "km_to_intermodal": "Km to a rail freight yard",
        "flood_frequency": "Street-flooding incidents a year within 1 km",
        "storm_frequency": "Hail and electrical-storm days a year",
    },
}


def feature_labels(region_key: str) -> dict[str, str]:
    return {**FEATURE_LABELS, **FEATURE_LABELS_IN_REGION.get(region_key, {})}


@dataclass(frozen=True)
class Pattern:
    key: str
    label: str
    label_in_region: dict[str, str]
    describes: str
    label_column: str
    min_label: float
    features: tuple[str, ...]


PATTERNS = {
    "warehouse": Pattern(
        key="warehouse",
        label="hexagons with 250+ transportation & warehousing jobs (LODES)",
        label_in_region={"cdmx": "hexagons with 250+ freight trucking, courier and warehousing jobs (DENUE)"},
        describes="warehouses",
        label_column="warehouse_jobs",
        min_label=250,
        features=tuple(name for name in FEATURE_LABELS if name != "km_to_exchange"),
    ),
    "datacenter": Pattern(
        key="datacenter",
        label="hexagons with a known data center (PeeringDB + OpenStreetMap)",
        label_in_region={"cdmx": "hexagons with a known data center (PeeringDB + DENUE)"},
        describes="data centers",
        label_column="data_centers",
        min_label=1,
        features=tuple(name for name in FEATURE_LABELS if name != "km_to_exchange"),
    ),
}


class SitePatterns:
    def __init__(self, store: DataStore):
        self.store = store
        self._trained: dict[str, dict] = {}

    def model(self, key: str) -> dict:
        if key not in self._trained:
            self._trained[key] = self._load_or_train(PATTERNS[key])
        return self._trained[key]

    def fit_percentile(self, key: str) -> np.ndarray:
        """Every grid hexagon's fit, as the share of the region's hexagons that fit worse (0–1)."""
        return self.model(key)["percentile"]

    def _load_or_train(self, pattern: Pattern) -> dict:
        cache = self.store.models_dir / f"pattern_{pattern.key}.joblib"
        source = self.store.directory / "sites.parquet"
        trained = load_if_fresh(cache, source)
        if trained is None:
            trained = {**self._train(pattern), DATA_SIZE: data_size(source)}
            cache.parent.mkdir(exist_ok=True)
            joblib.dump(trained, cache)
        return trained

    def _train(self, pattern: Pattern) -> dict:
        sites = self.store.sites
        label = pattern.label_in_region.get(self.store.region.key, pattern.label)
        features = sites[[name for name in pattern.features if name in sites.columns]]
        labels = (sites[pattern.label_column] >= pattern.min_label).astype(int).to_numpy()
        if labels.sum() < MIN_POSITIVE_CELLS:
            raise ValueError(f"Only {labels.sum()} {label}; need >= {MIN_POSITIVE_CELLS} to learn the pattern.")
        medians = features.median()
        filled = features.fillna(medians)
        out_of_fold_gbm, out_of_fold_linear = spatial_cross_validation(filled, labels, sites[self.store.areas.district].to_numpy())
        auc_gbm, auc_linear = roc_auc_score(labels, out_of_fold_gbm), roc_auc_score(labels, out_of_fold_linear)
        use_gbm = auc_gbm >= auc_linear
        model = (gradient_boosting() if use_gbm else logistic()).fit(filled, labels)
        out_of_fold = out_of_fold_gbm if use_gbm else out_of_fold_linear
        top_decile = out_of_fold >= np.quantile(out_of_fold, 0.9)
        probability = model.predict_proba(filled)[:, 1]
        return dict(
            pattern=pattern.key,
            label=label,
            describes=pattern.describes,
            positive_cells=int(labels.sum()),
            cells=len(labels),
            kind="gradient boosting" if use_gbm else "logistic",
            auc_spatial_cv=float(max(auc_gbm, auc_linear)),
            capture_top10=float(labels[top_decile].sum() / labels.sum()),
            percentile=pd.Series(probability).rank(pct=True).to_numpy(),
            coefs=pd.Series(logistic().fit(filled, labels)[-1].coef_[0], index=features.columns),
            contrast=pd.DataFrame({"with_sites": features[labels == 1].median(), "elsewhere": features[labels == 0].median()}),
        )
