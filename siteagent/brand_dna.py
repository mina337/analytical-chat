from __future__ import annotations

import re
from pathlib import Path

import h3
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_LABELS, CatchmentIndex
from .store import DataStore

MIN_STORES = 15
DATA_SIZE = "data_size"


class BrandDNA:
    """Learns where a brand opens from all its stores vs. other urban cells, validated by leaving one district
    (alcaldía, county) out at a time (spatial cross-validation). Trained models are cached on disk."""

    def __init__(self, store: DataStore, catchments: CatchmentIndex):
        self.store = store
        self.catchments = catchments
        self._models: dict = {}

    def model(self, brand: str, radius: float | None = None) -> dict:
        radius = radius or self.catchments.radius
        key = (brand, radius)
        if key not in self._models:
            self._models[key] = self._load_or_train(brand, radius)
        return self._models[key]

    def fit_score(self, brand: str, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        trained = self.model(brand)
        probability = trained["model"].predict_proba(features.fillna(trained["median"]))[:, 1]
        percentile = np.searchsorted(trained["city_scores"], probability) / len(trained["city_scores"])
        return probability, percentile

    def explain(self, brand: str, feature_row: pd.Series, top: int = 4) -> list[dict]:
        """Local drivers: change in fit when one feature is set to the city median (works for any model)."""
        trained = self.model(brand)
        baseline_row = feature_row.fillna(trained["median"])
        baseline = trained["model"].predict_proba(baseline_row.to_frame().T)[:, 1][0]
        variants = pd.DataFrame([baseline_row] * len(FEATURE_LABELS))
        for i, feature in enumerate(FEATURE_LABELS):
            variants.iloc[i, variants.columns.get_loc(feature)] = trained["median"][feature]
        effects = baseline - trained["model"].predict_proba(variants)[:, 1]
        ranked = sorted(zip(FEATURE_LABELS, effects), key=lambda pair: -abs(pair[1]))
        return [
            dict(feature=FEATURE_LABELS[feature], effect=round(float(effect), 3), direction="helps" if effect > 0 else "hurts")
            for feature, effect in ranked[:top]
        ]

    def _load_or_train(self, brand: str, radius: float) -> dict:
        cache = self.store.models_dir / f"{re.sub(r'[^A-Za-z0-9]+', '_', brand)}_{int(radius)}.joblib"
        source = self.store.directory / "businesses.parquet"
        trained = load_if_fresh(cache, source)
        if trained is None:
            trained = {**self._train(brand, radius), DATA_SIZE: data_size(source)}
            cache.parent.mkdir(exist_ok=True)
            joblib.dump(trained, cache)
        return trained

    def _train(self, brand: str, radius: float) -> dict:
        stores = self.store.brand_stores(brand)
        if len(stores) < MIN_STORES:
            raise ValueError(f"{brand} has only {len(stores)} stores in the data; need >= {MIN_STORES} to learn its DNA.")
        grid = self._training_grid()
        centres = np.array([h3.cell_to_latlng(cell) for cell in grid.h9])
        features = self.catchments.features_at(centres[:, 0], centres[:, 1], radius, exclude_brand=brand)
        labels = grid.h9.isin(set(stores.h9)).astype(int).values
        medians = features.median()
        filled = features.fillna(medians)
        out_of_fold_gbm, out_of_fold_linear = spatial_cross_validation(filled, labels, grid.district.values)
        auc_gbm, auc_linear = roc_auc_score(labels, out_of_fold_gbm), roc_auc_score(labels, out_of_fold_linear)
        use_gbm = auc_gbm >= auc_linear
        model = (gradient_boosting() if use_gbm else logistic()).fit(filled, labels)
        out_of_fold = out_of_fold_gbm if use_gbm else out_of_fold_linear
        top_decile = out_of_fold >= np.quantile(out_of_fold, 0.9)
        linear = logistic().fit(filled, labels)
        return dict(
            brand=brand,
            n_stores=len(stores),
            n_cells=len(grid),
            pos_cells=int(labels.sum()),
            model=model,
            kind="gradient boosting" if use_gbm else "logistic",
            auc_spatial_cv=float(max(auc_gbm, auc_linear)),
            auc_gbm=float(auc_gbm),
            auc_logistic=float(auc_linear),
            capture_top10=float(labels[top_decile].sum() / max(labels.sum(), 1)),
            median=medians,
            city_scores=np.sort(model.predict_proba(filled)[:, 1]),
            coefs=pd.Series(linear[-1].coef_[0], index=features.columns),
            contrast=pd.DataFrame({"brand_cells": features[labels == 1].median(), "other_cells": features[labels == 0].median()}),
            radius=radius,
        )

    def _training_grid(self) -> pd.DataFrame:
        grid = (
            self.store.micro.groupby("h9")
            .agg(units=("units", "sum"), pop=("pobtot", "sum"), district=(self.store.areas.district, _most_common))
            .reset_index()
        )
        region = self.store.region
        urban = (grid.units >= region.min_cell_units) | (grid["pop"] >= region.min_cell_residents)
        return grid[urban].reset_index(drop=True)


def load_if_fresh(cache: Path, source: Path) -> dict | None:
    """A cached model, unless its data has been rebuilt since it was trained (the data file's size changed).
    Size, not modification time, because copying a store (a deploy, a git checkout) resets times."""
    if not cache.exists():
        return None
    trained = joblib.load(cache)
    return trained if trained.get(DATA_SIZE, data_size(source)) == data_size(source) else None


def data_size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def spatial_cross_validation(features: pd.DataFrame, labels: np.ndarray, groups: np.ndarray):
    out_of_fold_gbm, out_of_fold_linear = np.zeros(len(labels)), np.zeros(len(labels))
    for group in np.unique(groups):
        test = groups == group
        train = ~test
        if labels[train].sum() < 5:
            continue
        out_of_fold_gbm[test] = gradient_boosting().fit(features[train], labels[train]).predict_proba(features[test])[:, 1]
        out_of_fold_linear[test] = logistic().fit(features[train], labels[train]).predict_proba(features[test])[:, 1]
    return out_of_fold_gbm, out_of_fold_linear


def gradient_boosting() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, class_weight="balanced", random_state=0
    )


def logistic():
    return make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000))


def _most_common(values: pd.Series) -> str:
    return values.mode().iat[0] if len(values) else ""
