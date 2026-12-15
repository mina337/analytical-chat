"""Huff market share for candidate sites, using Atlas's tested market model with the chosen parameters."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from siteagent import huff
from siteagent.store import DataStore


def run(inputs: dict[str, pd.DataFrame], parameters: dict, data_dir: Path) -> pd.DataFrame:
    huff.DISTANCE_DECAY = float(parameters["distance_decay"])
    huff.MAX_TRIP_M = float(parameters["max_trip_m"])
    candidates = inputs["candidates"].reset_index(drop=True)
    model = huff.MarketModel(DataStore.load(data_dir))
    capture = model.capture(candidates.lat.values, candidates.lon.values, parameters["brand"], float(parameters["own_brand_attraction"]))
    return pd.concat([candidates, capture.round(4)], axis=1)
