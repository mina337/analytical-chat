"""Monte-Carlo robustness of a weighted ranking: how often each candidate stays in the top k as the weights vary."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from siteagent.geo import spaced_indices

SEED = 7
DIRICHLET_FLOOR = 0.5
ROBUST, FRAGILE = 0.6, 0.3


def run(inputs: dict[str, pd.DataFrame], parameters: dict, data_dir: Path) -> pd.DataFrame:
    candidates = inputs["candidates"].reset_index(drop=True)
    weights = {factor: float(weight) for factor, weight in parameters["weights"].items()}
    missing = [factor for factor in weights if factor not in candidates.columns]
    if missing:
        raise ValueError(f"weights name columns the candidates lack: {missing}")
    factors = candidates[list(weights)].apply(pd.to_numeric, errors="coerce").rank(pct=True).fillna(0).to_numpy()
    base = np.array(list(weights.values()))
    score = factors @ base / base.sum() * 100
    top_k, spacing = int(parameters["top_k"]), float(parameters["min_spacing_m"])
    stay = _stay_in_top(candidates, factors, base, top_k, int(parameters["draws"]), float(parameters["concentration"]), spacing)
    order = np.argsort(-score, kind="stable")
    rank = np.empty(len(score), dtype=int)
    rank[order] = np.arange(1, len(score) + 1)
    return candidates.assign(score=score.round(2), rank=rank, stay_in_top=stay.round(4), robustness=[_label(value) for value in stay])


def _stay_in_top(candidates, factors, base, top_k, draws, concentration, spacing) -> np.ndarray:
    generator = np.random.default_rng(SEED)
    alpha = base / base.sum() * concentration + DIRICHLET_FLOOR
    simulated = factors @ generator.dirichlet(alpha, draws).T
    hits = np.zeros(len(candidates))
    for draw in range(draws):
        order = np.argsort(-simulated[:, draw], kind="stable")
        if spacing > 0:
            chosen = order[spaced_indices(candidates.lat.values[order], candidates.lon.values[order], top_k, spacing)]
        else:
            chosen = order[:top_k]
        hits[chosen] += 1
    return hits / draws


def _label(share: float) -> str:
    return "robust" if share >= ROBUST else "borderline" if share >= FRAGILE else "fragile"
