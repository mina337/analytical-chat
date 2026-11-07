"""Trains and caches Brand-DNA models for every brand with enough stores: python -m siteagent.pretrain"""

from __future__ import annotations

from .brand_dna import MIN_STORES
from .engine import Engine


def main() -> None:
    engine = Engine()
    for brand, stores in engine.brand_store_counts().items():
        if stores >= MIN_STORES:
            report(brand, stores, engine.brand_model(brand))


def report(brand: str, stores: int, trained: dict) -> None:
    print(
        f"{brand:24s} stores={stores:5d} model={trained['kind']:18s} "
        f"spatialCV_AUC={trained['auc_spatial_cv']:.3f} top10%_capture={trained['capture_top10']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
