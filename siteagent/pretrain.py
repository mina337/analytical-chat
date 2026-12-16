"""Trains and caches Brand-DNA models for every brand with enough stores, and the learned use-case patterns where the
region has a site grid: python -m siteagent.pretrain [--region dfw]

A cached model is reused only while its store is unchanged (same data-file size), so rebuilding a store retrains its
models and an interrupted run resumes where it stopped."""

from __future__ import annotations

import argparse

from .brand_dna import MIN_STORES
from .engine import Engine
from .region import load_region
from .site_patterns import PATTERNS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--region")
    engine = Engine(region=load_region(parser.parse_args().region))
    for brand, stores in engine.brand_store_counts().items():
        if stores >= MIN_STORES:
            report(brand, stores, engine.brand_model(brand))
    if engine.suitability:
        for key in PATTERNS:
            report_pattern(engine.suitability.patterns.model(key))


def report(brand: str, stores: int, trained: dict) -> None:
    print(
        f"{brand:24s} stores={stores:5d} model={trained['kind']:18s} "
        f"spatialCV_AUC={trained['auc_spatial_cv']:.3f} top10%_capture={trained['capture_top10']:.2f}",
        flush=True,
    )


def report_pattern(trained: dict) -> None:
    print(
        f"pattern {trained['pattern']:16s} positives={trained['positive_cells']:5d} model={trained['kind']:18s} "
        f"spatialCV_AUC={trained['auc_spatial_cv']:.3f} top10%_capture={trained['capture_top10']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
