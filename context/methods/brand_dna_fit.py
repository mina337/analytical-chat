"""Brand DNA fit for points, using Atlas's spatially cross-validated brand models."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from siteagent.brand_dna import MIN_STORES, BrandDNA
from siteagent.features import CatchmentIndex
from siteagent.store import DataStore


def run(inputs: dict[str, pd.DataFrame], parameters: dict, data_dir: Path) -> pd.DataFrame:
    store = DataStore.load(data_dir)
    brand = parameters["brand"]
    stores = int((store.businesses.brand == brand).sum())
    if stores < MIN_STORES:
        raise ValueError(f"{brand} has {stores} stores; Brand DNA needs at least {MIN_STORES}")
    catchments = CatchmentIndex(store)
    dna = BrandDNA(store, catchments)
    points = inputs["points"].reset_index(drop=True)
    probability, percentile = dna.fit_score(brand, catchments.features_at(points.lat.values, points.lon.values))
    model = dna.model(brand)
    return points.assign(
        fit_probability=probability.round(4), fit_percentile=percentile.round(4), auc_spatial_cv=round(model["auc_spatial_cv"], 3)
    )
