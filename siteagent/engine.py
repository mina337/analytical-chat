"""Site-selection engine. Every number the agent says comes from here (or from run_sql).

Ideas that go beyond rank-by-weights (TomTom's agent toolkit):
  1. Brand DNA        - learns where a brand actually opens, from ALL its stores city-wide (spatially
                        cross-validated by alcaldía, so the accuracy we report is honest).
  2. Huff capture     - gravity model of demand vs. every competitor: how much demand a new store captures,
                        and how much of that it steals from the brand's own stores (cannibalisation).
  3. Robust ranking   - Monte-Carlo over the weights: P(site stays in the top-k) when the user's weights
                        are uncertain. A pick that only wins under one exact weighting is flagged.
  4. Glass box        - each pick gets points per factor, model drivers, evidence and a data-confidence grade.
  5. What-if          - simulate a competitor opening, or the brand opening a store, anywhere.
"""
from __future__ import annotations
import math, re, unicodedata, json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd, h3
from sklearn.neighbors import BallTree

R_EARTH = 6371000.0
STORE = Path(__file__).resolve().parent.parent / "data" / "store"

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().upper()
    return re.sub(r"[^A-Z0-9 ]", " ", s).strip()

def clean_name(s):
    return re.sub(r"^\s*\d+\s+", "", str(s)).title()

def meters(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.asarray, (lat1, lon1, lat2, lon2))
    x = np.radians(lon2 - lon1) * np.cos(np.radians((lat1 + lat2) / 2)); y = np.radians(lat2 - lat1)
    return R_EARTH * np.hypot(x, y)

# Columns summed inside a catchment
SUM_COLS = ["units", "workers", "office_workers", "coffee", "chain_coffee", "mall_units", "market_units",
            "street_vendors", "new_units", "transit", "n_cafe", "n_food", "n_bar", "n_grocery_big", "n_food_retail",
            "n_retail", "n_hotel", "n_culture", "n_higher_ed", "n_school", "n_health", "n_fitness_leisure", "n_office",
            "pobtot", "p_15ymas", "school_x", "p15_w", "vivpar_hab", "vph_autom", "vph_inter", "p_18a24"]

# Model features (derived from a catchment). Human labels are used in every explanation.
FEATURES = {
    "log_workers": "Daytime workers", "log_office": "Office workers", "log_residents": "Residents",
    "log_units": "Business density", "log_food": "Restaurants & food", "log_retail": "Retail shops",
    "log_coffee": "Coffee shops (rivals)", "log_mall": "Shopping-centre units", "log_market": "Public-market units",
    "log_hotel": "Hotels", "log_culture": "Museums, theatres, culture", "log_higher_ed": "Universities",
    "log_health": "Clinics & hospitals", "transit_n": "Metro / rail / BRT nodes",
    "schooling": "Avg. years of schooling", "car_share": "Households with a car", "internet_share": "Households with internet",
    "young_share": "Share aged 18-24", "vendor_share": "Street-vendor share", "new_share": "Businesses opened since 2024",
}

FACTORS = {  # factor -> (label, default weight)
    "brand_fit": ("Brand DNA fit (learned)", 25), "net_capture": ("Net demand captured (Huff)", 25),
    "footfall": ("Footfall proxy (workers+residents+visitors)", 15), "affluence": ("Affluence (schooling, cars, internet)", 10),
    "transit": ("Transit access", 10), "anchors": ("Anchors (hotels, culture, universities, malls)", 10),
    "low_competition": ("Low direct competition", 5),
}

@dataclass
class Area:
    name: str
    micro: pd.DataFrame
    kind: str
    def center(self): return float(self.micro.lat.mean()), float(self.micro.lon.mean())
    def boundary(self):
        cells = sorted(set(self.micro.h9))
        shapes = h3.cells_to_geo(cells)
        return shapes

class Engine:
    def __init__(self, store: Path | str = STORE):
        store = Path(store)
        self.micro = pd.read_parquet(store / "micro.parquet").reset_index(drop=True)
        self.micro = self.micro[self.micro.lat.between(19.0, 19.65) & self.micro.lon.between(-99.4, -98.9)].reset_index(drop=True)
        self.biz = pd.read_parquet(store / "businesses.parquet", columns=[
            "id", "name", "code", "activity", "category", "brand", "coffee", "transit", "workers", "street", "colonia",
            "alcaldia", "cp", "center_type", "center_name", "unit_type", "year", "lat", "lon", "h9", "h10"])
        self.blocks = pd.read_parquet(store / "blocks.parquet")
        self.osm = pd.read_parquet(store / "osm_pois.parquet") if (store / "osm_pois.parquet").exists() else None
        self.streets = pd.read_parquet(store / "osm_streets.parquet") if (store / "osm_streets.parquet").exists() else None
        self.store_dir = store
        self.M = self.micro[SUM_COLS].to_numpy(np.float64)
        self.h10_idx = {h: i for i, h in enumerate(self.micro.h10)}
        self.tree = BallTree(np.radians(self.micro[["lat", "lon"]].to_numpy()), metric="haversine")
        tr = self.biz[self.biz.transit != ""]
        self.transit = tr[["lat", "lon", "name", "transit"]].reset_index(drop=True)
        self.transit_tree = BallTree(np.radians(self.transit[["lat", "lon"]].to_numpy()), metric="haversine")
        self.brands = sorted(self.biz.loc[self.biz.brand != "", "brand"].unique())
        self._models: dict = {}

    # ------------------------------------------------------------------ areas
    @staticmethod
    def _main_cluster(sel: pd.DataFrame, min_share=0.15) -> pd.DataFrame:
        """Keep the spatially contiguous part(s) of an area. DENUE has mis-keyed postal codes / colonia names
        that scatter a few records kilometres away; they must not become candidates."""
        if len(sel) < 3: return sel
        units = sel.groupby("h9").units.sum(); cells = set(units.index); comp, seen = [], set()
        for c in cells:
            if c in seen: continue
            stack, grp = [c], []
            seen.add(c)
            while stack:
                x = stack.pop(); grp.append(x)
                for n in h3.grid_disk(x, 2):
                    if n in cells and n not in seen: seen.add(n); stack.append(n)
            comp.append((units[grp].sum(), grp))
        comp.sort(key=lambda t: -t[0]); top = comp[0][0]
        keep = set(g for u, grp in comp if u >= min_share * top for g in grp)
        return sel[sel.h9.isin(keep)]

    def resolve_area(self, query: str) -> Area:
        a = self._resolve_area(query)
        if a.kind in ("postal_code", "colonia"): a.micro = self._main_cluster(a.micro)
        return a

    def _resolve_area(self, query: str) -> Area:
        q = str(query).strip(); m = self.micro
        mm = re.match(r"^\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\s*(?:,\s*(\d+))?", q)
        if mm:
            la, lo, r = float(mm.group(1)), float(mm.group(2)), float(mm.group(3) or 800)
            sel = m[meters(la, lo, m.lat, m.lon) <= r]
            return Area(f"{r:.0f} m around {la:.5f},{lo:.5f}", sel, "radius")
        if re.fullmatch(r"\d{4,5}", q):
            cp = q.zfill(5); sel = m[m.cp == cp]
            if len(sel): return Area(f"CP {cp}", sel, "postal_code")
        nq = norm(q)
        for alc in m.alcaldia.unique():
            if alc and (norm(alc) == nq or (len(nq) > 5 and nq in norm(alc))):
                return Area(alc, m[m.alcaldia == alc], "alcaldia")
        cols = pd.Series(m.colonia.unique()); ncols = cols.map(norm)
        hit = cols[ncols == nq]
        if not len(hit): hit = cols[ncols.str.contains(r"\b" + re.escape(nq) + r"\b", regex=True)]
        if len(hit):
            sel = m[m.colonia.isin(hit)]
            return Area(f"{q.title()} ({len(hit)} colonia{'s' if len(hit) > 1 else ''})", sel, "colonia")
        if nq in ("CDMX", "CIUDAD DE MEXICO", "MEXICO CITY", "CITY"):
            return Area("Ciudad de México", m, "city")
        # fall back to a named place in DENUE (e.g. 'Zocalo', 'Bellas Artes', 'Torre Mayor')
        nb = self.biz[self.biz.name.str.upper().str.contains(re.escape(q.upper()), na=False)]
        if len(nb):
            la, lo = nb.lat.median(), nb.lon.median()
            return Area(f"800 m around '{q}'", m[meters(la, lo, m.lat, m.lon) <= 800], "radius")
        raise ValueError(f"Could not resolve area '{query}'. Try a postal code, colonia, alcaldía or 'lat,lon,radius_m'.")

    # ------------------------------------------------------------------ catchments & features
    def _brand_matrix(self, brand: str | None):
        """Per-micro sums for the brand's own stores, so features never 'see' the label."""
        B = np.zeros_like(self.M)
        if not brand: return B
        b = self.biz[self.biz.brand == brand]
        if not len(b): return B
        idx = b.h10.map(self.h10_idx).dropna().astype(int)
        cols = {c: i for i, c in enumerate(SUM_COLS)}
        bi = b.loc[idx.index]
        np.add.at(B[:, cols["units"]], idx.values, 1)
        np.add.at(B[:, cols["workers"]], idx.values, bi.workers.values)
        np.add.at(B[:, cols["coffee"]], idx.values, bi.coffee.values.astype(float))
        np.add.at(B[:, cols["chain_coffee"]], idx.values, bi.coffee.values.astype(float))
        for cat in bi.category.unique():
            c = "n_" + cat
            if c in cols:
                mk = (bi.category == cat).values
                np.add.at(B[:, cols[c]], idx.values[mk], 1)
        return B

    def catchment(self, lat, lon, radius=400.0, brand: str | None = None) -> pd.DataFrame:
        lat = np.atleast_1d(lat).astype(float); lon = np.atleast_1d(lon).astype(float)
        ind = self.tree.query_radius(np.radians(np.c_[lat, lon]), r=radius / R_EARTH)
        X = self.M - (self._brand_cache(brand) if brand else 0)
        S = np.vstack([X[i].sum(0) if len(i) else np.zeros(X.shape[1]) for i in ind])
        df = pd.DataFrame(S, columns=SUM_COLS)
        d, _ = self.transit_tree.query(np.radians(np.c_[lat, lon]), k=1)
        df["transit_m"] = d[:, 0] * R_EARTH
        df["lat"], df["lon"] = lat, lon
        return df

    @lru_cache(maxsize=32)
    def _brand_cache_key(self, brand): return self._brand_matrix(brand)
    def _brand_cache(self, brand): return self._brand_cache_key(brand)

    @staticmethod
    def features(c: pd.DataFrame) -> pd.DataFrame:
        f = pd.DataFrame(index=c.index)
        lg = lambda s: np.log1p(np.clip(s, 0, None))
        f["log_workers"] = lg(c.workers); f["log_office"] = lg(c.office_workers); f["log_residents"] = lg(c.pobtot)
        f["log_units"] = lg(c.units); f["log_food"] = lg(c.n_food + c.n_bar); f["log_retail"] = lg(c.n_retail + c.n_food_retail)
        f["log_coffee"] = lg(c.coffee); f["log_mall"] = lg(c.mall_units); f["log_market"] = lg(c.market_units)
        f["log_hotel"] = lg(c.n_hotel); f["log_culture"] = lg(c.n_culture); f["log_higher_ed"] = lg(c.n_higher_ed)
        f["log_health"] = lg(c.n_health); f["transit_n"] = np.exp(-c.transit_m / 400.0)
        f["schooling"] = (c.school_x / c.p15_w.replace(0, np.nan)).fillna(np.nan)
        f["car_share"] = c.vph_autom / c.vivpar_hab.replace(0, np.nan)
        f["internet_share"] = c.vph_inter / c.vivpar_hab.replace(0, np.nan)
        f["young_share"] = c.p_18a24 / c.pobtot.replace(0, np.nan)
        f["vendor_share"] = c.street_vendors / c.units.replace(0, np.nan)
        f["new_share"] = c.new_units / c.units.replace(0, np.nan)
        return f[list(FEATURES)]

    # ------------------------------------------------------------------ brand DNA (learned model)
    def brand_model(self, brand: str, radius=400.0):
        key = (brand, radius)
        if key in self._models: return self._models[key]
        import joblib
        cache = self.store_dir / "models" / f"{re.sub(r'[^A-Za-z0-9]+', '_', brand)}_{int(radius)}.joblib"
        if cache.exists():
            self._models[key] = joblib.load(cache); return self._models[key]
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.metrics import roc_auc_score
        b = self.biz[self.biz.brand == brand]
        if len(b) < 15: raise ValueError(f"{brand} has only {len(b)} stores in DENUE; need >= 15 to learn its DNA.")
        # training grid = res-9 cells across the city with real urban activity
        g = self.micro.groupby("h9").agg(units=("units", "sum"), pop=("pobtot", "sum"), alc=("alcaldia", lambda s: s.mode().iat[0] if len(s) else "")).reset_index()
        g = g[(g.units >= 10) | (g["pop"] >= 300)].reset_index(drop=True)
        ll = np.array([h3.cell_to_latlng(c) for c in g.h9])
        C = self.catchment(ll[:, 0], ll[:, 1], radius, brand=brand)
        X = self.features(C)
        y = g.h9.isin(set(b.h9)).astype(int).values
        groups = g.alc.values
        med = X.median()
        Xf = X.fillna(med)
        gbm = lambda: HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, class_weight="balanced", random_state=0)
        lr = lambda: make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000))
        oof_g = np.zeros(len(y)); oof_l = np.zeros(len(y))
        for alc in np.unique(groups):           # leave-one-alcaldía-out = spatial CV
            te = groups == alc; tr = ~te
            if y[tr].sum() < 5: continue
            oof_g[te] = gbm().fit(Xf[tr], y[tr]).predict_proba(Xf[te])[:, 1]
            oof_l[te] = lr().fit(Xf[tr], y[tr]).predict_proba(Xf[te])[:, 1]
        auc_g, auc_l = roc_auc_score(y, oof_g), roc_auc_score(y, oof_l)
        use_gbm = auc_g >= auc_l
        model = (gbm() if use_gbm else lr()).fit(Xf, y)
        p = model.predict_proba(Xf)[:, 1]
        oof = oof_g if use_gbm else oof_l
        top10 = oof >= np.quantile(oof, 0.9)
        capture10 = float(y[top10].sum() / max(y.sum(), 1))
        linear = lr().fit(Xf, y)
        coefs = pd.Series(linear[-1].coef_[0], index=X.columns)
        # stores vs city contrast (median, readable)
        contrast = pd.DataFrame({"brand_cells": X[y == 1].median(), "other_cells": X[y == 0].median()})
        out = dict(brand=brand, n_stores=int(len(b)), n_cells=int(len(g)), pos_cells=int(y.sum()), model=model,
                   kind="gradient boosting" if use_gbm else "logistic", auc_spatial_cv=float(max(auc_g, auc_l)),
                   auc_gbm=float(auc_g), auc_logistic=float(auc_l), capture_top10=capture10, median=med,
                   city_scores=np.sort(p), coefs=coefs, contrast=contrast, radius=radius)
        self._models[key] = out
        cache.parent.mkdir(exist_ok=True); joblib.dump(out, cache)
        return out

    def fit_score(self, brand, feats: pd.DataFrame):
        bm = self.brand_model(brand)
        p = bm["model"].predict_proba(feats.fillna(bm["median"]))[:, 1]
        pct = np.searchsorted(bm["city_scores"], p) / len(bm["city_scores"])
        return p, pct

    def explain_fit(self, brand, feats_row: pd.Series, top=4):
        """Local drivers: change in fit when one feature is set to the city median (works for any model)."""
        bm = self.brand_model(brand); base = feats_row.fillna(bm["median"])
        p0 = bm["model"].predict_proba(base.to_frame().T)[:, 1][0]
        rows = []
        X = pd.DataFrame([base] * len(FEATURES));
        for i, f in enumerate(FEATURES): X.iloc[i, X.columns.get_loc(f)] = bm["median"][f]
        p = bm["model"].predict_proba(X)[:, 1]
        for f, pi in zip(FEATURES, p): rows.append((f, p0 - pi))
        rows.sort(key=lambda r: -abs(r[1]))
        return [dict(feature=FEATURES[f], effect=round(float(e), 3), direction="helps" if e > 0 else "hurts") for f, e in rows[:top]]

    # ------------------------------------------------------------------ competitors & Huff
    def competitor_set(self, brand: str):
        b = self.biz[self.biz.brand == brand]
        vc = b.code.value_counts(normalize=True).cumsum()
        codes = list(vc[vc.shift(fill_value=0) < 0.85].index)
        comp = self.biz[self.biz.code.isin(codes)]
        if "722515" in codes: comp = comp[(comp.code != "722515") | comp.coffee]
        A = np.where(comp.brand == brand, 3.0, np.where(comp.brand != "", 2.0, 1.0))
        return comp.assign(attr=A, own=(comp.brand == brand)), codes

    def huff(self, cand_lat, cand_lon, brand, lam=2.0, max_m=1200.0, new_attr=3.0, extra_competitors=None):
        """Returns captured demand, cannibalised demand (taken from own stores) and net for each candidate."""
        cand_lat, cand_lon = np.atleast_1d(cand_lat), np.atleast_1d(cand_lon)
        comp, _ = self.competitor_set(brand)
        if extra_competitors is not None: comp = pd.concat([comp, extra_competitors], ignore_index=True)
        la0, la1 = cand_lat.min() - 0.012, cand_lat.max() + 0.012; lo0, lo1 = cand_lon.min() - 0.013, cand_lon.max() + 0.013
        dm = self.micro[self.micro.lat.between(la0, la1) & self.micro.lon.between(lo0, lo1)]
        demand = self.demand(dm)
        sc = comp[comp.lat.between(la0 - 0.012, la1 + 0.012) & comp.lon.between(lo0 - 0.013, lo1 + 0.013)]
        D = meters(dm.lat.values[:, None], dm.lon.values[:, None], sc.lat.values[None], sc.lon.values[None])
        K = np.where(D <= max_m, (np.maximum(D, 50) / 1000.0) ** -lam, 0) * sc.attr.values[None]
        den = K.sum(1); own = K[:, sc.own.values].sum(1)
        Dc = meters(dm.lat.values[:, None], dm.lon.values[:, None], cand_lat[None], cand_lon[None])
        Kc = np.where(Dc <= max_m, (np.maximum(Dc, 50) / 1000.0) ** -lam, 0) * new_attr
        tot = den[:, None] + Kc
        share_new = np.divide(Kc, tot, out=np.zeros_like(Kc), where=tot > 0)
        captured = (demand[:, None] * share_new).sum(0)
        own_before = np.where(den > 0, own / np.where(den > 0, den, 1), 0)
        own_after = np.divide(np.broadcast_to(own[:, None], tot.shape), tot, out=np.zeros_like(Kc), where=tot > 0)
        cannib = (demand[:, None] * (own_before[:, None] - own_after)).sum(0)
        return pd.DataFrame({"captured": captured, "cannibalised": cannib, "net": captured - cannib,
                             "cannib_ratio": np.where(captured > 0, cannib / captured, 0)})

    def demand(self, dm: pd.DataFrame):
        """Demand in person-equivalents, scaled by a spend index from schooling (income proxy)."""
        school = (dm.school_x / dm.p15_w.replace(0, np.nan)).fillna(10.5)
        spend = np.clip(school / 11.0, 0.6, 1.6)
        visitors = 25 * dm.n_hotel + 20 * dm.n_culture + 30 * dm.n_higher_ed + 0.3 * dm.mall_units
        return ((dm.pobtot + 0.7 * dm.workers + visitors) * spend).to_numpy(float)

    # ------------------------------------------------------------------ ranking
    def candidates(self, area: Area, min_units=4):
        c = area.micro[area.micro.units >= min_units]
        if len(c) > 600: c = c.nlargest(600, "units")
        return c

    def rank_sites(self, area_q: str, brand: str, k=5, weights: dict | None = None, min_brand_m=300.0,
                   spacing_m=250.0, robust_draws=400, radius=400.0):
        area = self.resolve_area(area_q)
        W = {f: w for f, (_, w) in FACTORS.items()}
        if weights: W.update({kk: float(v) for kk, v in weights.items() if kk in W})
        cand = self.candidates(area)
        if not len(cand): raise ValueError("No candidate cells with enough commercial activity in this area.")
        C = self.catchment(cand.lat.values, cand.lon.values, radius, brand=None)
        F = self.features(C)
        p, pct = self.fit_score(brand, F)
        hf = self.huff(cand.lat.values, cand.lon.values, brand)
        own = self.biz[self.biz.brand == brand]
        d_own = meters(cand.lat.values[:, None], cand.lon.values[:, None], own.lat.values[None], own.lon.values[None]).min(1) if len(own) else np.full(len(cand), 9e9)
        comp, codes = self.competitor_set(brand)
        near_comp = (meters(cand.lat.values[:, None], cand.lon.values[:, None], comp.lat.values[None], comp.lon.values[None]) <= 300).sum(1) if len(comp) < 20000 else 0
        mm = lambda s: (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0 + 0.5
        aff = pd.concat([F.schooling, F.car_share, F.internet_share], axis=1)
        aff = ((aff - aff.mean()) / aff.std()).mean(1).fillna(0)
        fac = pd.DataFrame({
            "brand_fit": pct,
            "net_capture": mm(pd.Series(hf.net.values)),
            "footfall": mm(np.log1p(C.workers + C.pobtot + 25 * C.n_hotel + 20 * C.n_culture)),
            "affluence": mm(aff.reset_index(drop=True)),
            "transit": np.exp(-C.transit_m.values / 400.0),
            "anchors": mm(np.log1p(C.n_hotel + C.n_culture + C.n_higher_ed + C.mall_units / 20)),
            "low_competition": 1 - mm(pd.Series(near_comp, dtype=float)),
        })
        wv = np.array([W[f] for f in FACTORS]); wv = wv / wv.sum() * 100
        pts = fac.values * wv[None]
        score = pts.sum(1)
        gate = np.where(d_own < min_brand_m, f"within {min_brand_m:.0f} m of an existing {brand}", "")
        res = cand[["h10", "lat", "lon", "colonia", "cp", "alcaldia"]].reset_index(drop=True).copy()
        res["score"] = score; res["gate"] = gate; res["dist_own_m"] = d_own; res["fit_prob"] = p; res["fit_pct"] = pct
        res = pd.concat([res, hf.reset_index(drop=True), C[["workers", "pobtot", "coffee", "transit_m"]].reset_index(drop=True),
                         pd.DataFrame(pts, columns=["pts_" + f for f in FACTORS])], axis=1)
        res["competitors_300m"] = near_comp
        ok = res[res.gate == ""]
        # robustness: Dirichlet around the user's weights
        rng = np.random.default_rng(7); okv = fac.values[ok.index]
        alpha = wv / wv.sum() * 30 + 0.5
        draws = rng.dirichlet(alpha, robust_draws) * 100
        sims = okv @ draws.T                                    # n_ok x draws
        topk_hits = np.zeros(len(ok))
        for j in range(robust_draws):
            order = np.argsort(-sims[:, j]); chosen = self._spaced(ok.lat.values[order], ok.lon.values[order], k, spacing_m)
            topk_hits[order[chosen]] += 1
        res["p_topk"] = 0.0
        res.loc[ok.index, "p_topk"] = topk_hits / robust_draws
        ok = res[res.gate == ""]
        order = np.argsort(-ok.score.values)
        chosen = self._spaced(ok.lat.values[order], ok.lon.values[order], k, spacing_m)
        picks = ok.iloc[order[chosen]].copy()
        picks["rank"] = range(1, len(picks) + 1)
        picks["corner"] = [self.nearest_streets(a, b) for a, b in zip(picks.lat, picks.lon)]
        picks["robustness"] = picks.p_topk.map(lambda v: "robust" if v >= 0.6 else ("fragile" if v < 0.3 else "moderate"))
        picks["confidence"] = [self.data_confidence(a, b) for a, b in zip(picks.lat, picks.lon)]
        picks["drivers"] = [self.explain_fit(brand, F.iloc[i]) for i in picks.index]
        return dict(area=area, brand=brand, weights=dict(zip(FACTORS, wv.round(1))), candidates=res, picks=picks,
                    n_candidates=len(res), n_gated=int((res.gate != "").sum()), competitor_codes=codes)

    @staticmethod
    def _spaced(lat, lon, k, spacing):
        chosen = []
        for i in range(len(lat)):
            if all(meters(lat[i], lon[i], lat[j], lon[j]) >= spacing for j in chosen): chosen.append(i)
            if len(chosen) == k: break
        return chosen

    def find_whitespace(self, area_q, brand, k=8, min_brand_m=800.0):
        """Places that look like the brand's winners (high DNA fit) but have no brand store nearby."""
        area = self.resolve_area(area_q); cand = self.candidates(area, 3)
        C = self.catchment(cand.lat.values, cand.lon.values); F = self.features(C)
        p, pct = self.fit_score(brand, F)
        own = self.biz[self.biz.brand == brand]
        d = meters(cand.lat.values[:, None], cand.lon.values[:, None], own.lat.values[None], own.lon.values[None]).min(1)
        r = cand[["h10", "lat", "lon", "colonia", "alcaldia", "cp"]].reset_index(drop=True).assign(fit_pct=pct, dist_own_m=d)
        r["whitespace"] = 0.6 * r.fit_pct + 0.4 * np.clip(r.dist_own_m / 2000, 0, 1)   # TomTom-style blend, but fit is learned
        r = r[r.dist_own_m >= min_brand_m].sort_values("whitespace", ascending=False)
        idx = self._spaced(r.lat.values, r.lon.values, k, 400)
        out = r.iloc[idx].copy(); out["corner"] = [self.nearest_streets(a, b) for a, b in zip(out.lat, out.lon)]
        return dict(area=area, brand=brand, sites=out)

    # ------------------------------------------------------------------ site & area profiles
    def profile_site(self, lat, lon, brand=None, radius=400.0):
        C = self.catchment([lat], [lon], radius); F = self.features(C); c = C.iloc[0]
        tr_d, tr_i = self.transit_tree.query(np.radians([[lat, lon]]), k=3)
        near = self.biz[(abs(self.biz.lat - lat) < 0.004) & (abs(self.biz.lon - lon) < 0.004)].copy()
        near["d"] = meters(lat, lon, near.lat, near.lon); near = near[near.d <= radius]
        out = dict(lat=lat, lon=lon, radius_m=radius, corner=self.nearest_streets(lat, lon),
                   businesses=int(c.units), daytime_workers=int(c.workers), office_workers=int(c.office_workers),
                   residents=int(c.pobtot), coffee_shops=int(c.coffee), hotels=int(c.n_hotel), culture=int(c.n_culture),
                   universities=int(c.n_higher_ed), avg_schooling=round(float(F.schooling.iat[0]), 1) if pd.notna(F.schooling.iat[0]) else None,
                   car_share=round(float(F.car_share.iat[0]), 2) if pd.notna(F.car_share.iat[0]) else None,
                   nearest_transit=[dict(name=self.transit.name.iat[i].title(), kind=self.transit.transit.iat[i], m=int(d * R_EARTH)) for d, i in zip(tr_d[0], tr_i[0])],
                   top_categories=near.activity.value_counts().head(6).to_dict(),
                   brands_nearby=near[near.brand != ""].groupby("brand").d.min().round().astype(int).sort_values().to_dict(),
                   confidence=self.data_confidence(lat, lon))
        if brand:
            p, pct = self.fit_score(brand, F); h = self.huff([lat], [lon], brand).iloc[0]
            own = self.biz[self.biz.brand == brand]
            out.update(brand=brand, fit_percentile=round(float(pct[0]) * 100), drivers=self.explain_fit(brand, F.iloc[0]),
                       huff_captured=round(float(h.captured)), huff_cannibalised=round(float(h.cannibalised)),
                       cannibalisation_ratio=round(float(h.cannib_ratio), 2),
                       nearest_own_m=int(meters(lat, lon, own.lat, own.lon).min()) if len(own) else None)
        return out

    def area_profile(self, area_q):
        area = self.resolve_area(area_q); m = area.micro
        biz = self.area_businesses(area)
        city = self.biz
        # location quotient: share of a category here vs. city share (what is this area *special* at?)
        here = biz.activity.value_counts(normalize=True); cs = city.activity.value_counts(normalize=True)
        lq = (here / cs).dropna(); cnt = biz.activity.value_counts()
        lq = lq[cnt.reindex(lq.index).fillna(0) >= 15].sort_values(ascending=False)
        km2 = m.h9.nunique() * 0.1053
        school = m.school_x.sum() / max(m.p15_w.sum(), 1)
        city_school = self.micro.school_x.sum() / self.micro.p15_w.sum()
        return dict(area=area.name, kind=area.kind, cells=int(len(m)), approx_km2=round(km2, 2),
                    businesses=int(len(biz)), per_km2=int(len(biz) / max(km2, 0.01)),
                    city_per_km2=int(len(city) / (self.micro.h9.nunique() * 0.1053)),
                    daytime_workers=int(biz.workers.sum()), residents=int(m.pobtot.sum()),
                    avg_schooling=round(float(school), 1), city_avg_schooling=round(float(city_school), 1),
                    car_share=round(float(m.vph_autom.sum() / max(m.vivpar_hab.sum(), 1)), 2),
                    street_vendor_share=round(float((biz.unit_type == "Semifijo").mean()), 3),
                    opened_since_2024=round(float((biz.year >= 2024).mean()), 3),
                    transit_nodes=int(m.transit.sum()),
                    specialities=[dict(activity=a, lq=round(float(v), 1), n=int(cnt[a])) for a, v in lq.head(8).items()],
                    top_activities=cnt.head(8).to_dict(),
                    brands=biz[biz.brand != ""].brand.value_counts().to_dict(),
                    top_streets=biz.street.str.title().value_counts().head(6).to_dict(),
                    top_centers=biz[biz.center_name.notna() & (biz.center_name != "SIN NOMBRE")].center_name.str.title().value_counts().head(5).to_dict())

    def area_businesses(self, area: Area) -> pd.DataFrame:
        if area.kind == "alcaldia": return self.biz[self.biz.alcaldia == area.name]
        if area.kind == "city": return self.biz
        b = self.biz[self.biz.h10.isin(set(area.micro.h10))]
        if area.kind == "postal_code": b = b[b.cp == area.name.split()[-1]]
        return b

    def city_feature_scale(self):
        if not hasattr(self, "_fscale"):
            s = self.micro[self.micro.units >= 3].sample(2000, random_state=0)
            F = self.features(self.catchment(s.lat.values, s.lon.values))
            self._fscale = (F.median(), F.std().replace(0, 1))
        return self._fscale

    def compare_sites(self, points: list[tuple[float, float]], brand: str):
        rows = []
        for la, lo in points:
            p = self.profile_site(la, lo, brand); p.pop("top_categories", None); rows.append(p)
        # pairwise overlap of 400 m catchments
        ov = []
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                d = float(meters(*points[i], *points[j]))
                r = 400.0
                share = 0.0 if d >= 2 * r else (2 * r * r * math.acos(d / (2 * r)) - d / 2 * math.sqrt(4 * r * r - d * d)) / (math.pi * r * r)
                ov.append(dict(a=i + 1, b=j + 1, distance_m=int(d), catchment_overlap=round(share, 2)))
        return dict(sites=rows, overlaps=ov)

    def simulate_opening(self, lat, lon, brand, who="competitor", attr=2.0):
        """What-if: a competitor (or the brand itself) opens at lat/lon. Impact on each own store nearby."""
        comp, _ = self.competitor_set(brand)
        own = comp[comp.own & (meters(lat, lon, comp.lat, comp.lon) <= 1500)].copy()
        if not len(own): return dict(impact=[], note=f"No {brand} store within 1.5 km.")
        la0, la1, lo0, lo1 = lat - 0.02, lat + 0.02, lon - 0.022, lon + 0.022
        dm = self.micro[self.micro.lat.between(la0, la1) & self.micro.lon.between(lo0, lo1)]; dem = self.demand(dm)
        sc = comp[comp.lat.between(la0 - .01, la1 + .01) & comp.lon.between(lo0 - .011, lo1 + .011)]
        def shares(stores):
            D = meters(dm.lat.values[:, None], dm.lon.values[:, None], stores.lat.values[None], stores.lon.values[None])
            K = np.where(D <= 1200, (np.maximum(D, 50) / 1000) ** -2, 0) * stores.attr.values[None]
            return (dem[:, None] * K / np.maximum(K.sum(1, keepdims=True), 1e-9)).sum(0)
        before = pd.Series(shares(sc), index=sc.index)
        new = pd.DataFrame([dict(lat=lat, lon=lon, attr=3.0 if who == "brand" else attr, own=(who == "brand"), name="NEW", brand=brand if who == "brand" else "")])
        sc2 = pd.concat([sc, new], ignore_index=False)
        after = pd.Series(shares(sc2)[:-1], index=sc.index)
        imp = []
        for i, r in own.iterrows():
            if i in before.index:
                imp.append(dict(store=clean_name(r["name"]), street=str(r.get("street", "")).title(), distance_m=int(meters(lat, lon, r.lat, r.lon)),
                                demand_before=round(float(before[i])), demand_after=round(float(after[i])),
                                change_pct=round(float((after[i] / before[i] - 1) * 100), 1) if before[i] > 0 else 0.0, lat=r.lat, lon=r.lon))
        imp.sort(key=lambda x: x["change_pct"])
        return dict(impact=imp, total_change_pct=round(sum(x["demand_after"] - x["demand_before"] for x in imp) / max(sum(x["demand_before"] for x in imp), 1) * 100, 1))

    def lookalikes(self, brand, area_q, ref_lat=None, ref_lon=None, k=8):
        """Cells in an area most similar to a reference site. Default reference = the brand's most
        *representative* store (medoid in feature space) - without sales data we cannot call any store 'best'.
        similarity = share of the city's commercial cells that are LESS similar to the reference (0..1)."""
        med, sd = self.city_feature_scale()
        Zf = lambda F: ((F.fillna(med) - med) / sd).to_numpy()
        if ref_lat is None:
            own = self.biz[self.biz.brand == brand]
            Zo = Zf(self.features(self.catchment(own.lat.values, own.lon.values, brand=brand)))
            centre = np.median(Zo, 0); i = int(np.argmin(((Zo - centre) ** 2).sum(1)))
            ref_lat, ref_lon = own.lat.iat[i], own.lon.iat[i]
            ref_name = f"{clean_name(own.name.iat[i])} (most representative {brand} store)"
            zr = Zo[i]
        else:
            ref_name = f"{ref_lat:.5f},{ref_lon:.5f}"
            zr = Zf(self.features(self.catchment([ref_lat], [ref_lon])))[0]
        if not hasattr(self, "_city_Z"):
            s = self.micro[self.micro.units >= 3].sample(3000, random_state=1)
            self._city_Z = Zf(self.features(self.catchment(s.lat.values, s.lon.values)))
        dcity = np.sort(np.sqrt(((self._city_Z - zr) ** 2).sum(1)))
        area = self.resolve_area(area_q); cand = self.candidates(area, 3)
        d = np.sqrt(((Zf(self.features(self.catchment(cand.lat.values, cand.lon.values))) - zr) ** 2).sum(1))
        sim = 1 - np.searchsorted(dcity, d) / len(dcity)
        r = cand[["h10", "lat", "lon", "colonia", "alcaldia"]].reset_index(drop=True).assign(similarity=sim)
        r = r.sort_values("similarity", ascending=False); idx = self._spaced(r.lat.values, r.lon.values, k, 300)
        out = r.iloc[idx].copy(); out["corner"] = [self.nearest_streets(a, b) for a, b in zip(out.lat, out.lon)]
        return dict(reference=ref_name, ref_lat=ref_lat, ref_lon=ref_lon, sites=out)

    # ------------------------------------------------------------------ helpers
    def nearest_streets(self, lat, lon):
        b = self.biz[(abs(self.biz.lat - lat) < 0.0015) & (abs(self.biz.lon - lon) < 0.0015)]
        if not len(b): return f"{lat:.5f}, {lon:.5f}"
        b = b.assign(d=meters(lat, lon, b.lat, b.lon)).sort_values("d").head(40)
        st = b.groupby(b.street.fillna("").str.title().str.replace(r"^(\d+ (?:Poniente|Oriente|Norte|Sur)\b)", r"Eje \1", regex=True)).d.min().sort_values()
        seen, out = set(), []
        for s in st.index:
            k = norm(s)
            if s and k not in seen and k not in ("NINGUNO", "SIN NOMBRE"): seen.add(k); out.append(s)
        st = out[:2]
        return " & ".join(st) if st else f"{lat:.5f}, {lon:.5f}"

    def data_confidence(self, lat, lon):
        b = self.blocks[(abs(self.blocks.lat - lat) < 0.004) & (abs(self.blocks.lon - lon) < 0.004)]
        z = self.biz[(abs(self.biz.lat - lat) < 0.003) & (abs(self.biz.lon - lon) < 0.003)]
        block_geo = float((b.geo == "block").mean()) if len(b) else 0
        fresh = float((z.year >= 2023).mean()) if len(z) else 0
        stacked = float(z.groupby(["lat", "lon"]).size().gt(10).sum() > 3) if len(z) else 0
        s = 0.5 * block_geo + 0.4 * min(fresh / 0.4, 1) + 0.1 * (1 - stacked)
        return "A" if s >= 0.75 else ("B" if s >= 0.5 else "C")

    def city_brand_counts(self):
        return self.biz[self.biz.brand != ""].brand.value_counts()
