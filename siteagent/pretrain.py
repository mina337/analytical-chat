"""Pre-train and cache Brand-DNA models for every brand with >= 15 stores:  python -m siteagent.pretrain"""
from .engine import Engine
if __name__ == "__main__":
    e = Engine()
    for b, n in e.city_brand_counts().items():
        if n < 15: continue
        m = e.brand_model(b)
        print(f"{b:24s} stores={n:5d} model={m['kind']:18s} spatialCV_AUC={m['auc_spatial_cv']:.3f} top10%_capture={m['capture_top10']:.2f}", flush=True)
