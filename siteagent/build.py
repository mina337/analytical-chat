"""Data-layer builder: turns raw INEGI DENUE + Censo 2020 (+ optional OSM) into a city-wide
feature store the agent can query for ANY area in Ciudad de México.

Output (data/store/):
  businesses.parquet  one row per establishment (slim, typed, brand-tagged, H3-indexed)
  blocks.parquet      census blocks with coordinates (DENUE block centroid, AGEB fallback)
  micro.parquet       H3 res-10 micro-cells (~66 m edge) with summed layers  <- engine core
  osm_*.parquet       optional OSM layers (only where OSM extracts exist)

Usage:  python -m siteagent.build --raw data/raw --out data/store
"""
from __future__ import annotations
import argparse, io, json, re, zipfile
from pathlib import Path
import numpy as np, pandas as pd, h3

# ---- brand dictionary (regex on establishment name) -------------------------------------------
BRANDS = {
    "Starbucks": r"STARBUCKS", "Cielito Querido": r"CIELITO QUERIDO", "Punta del Cielo": r"PUNTA DEL CIELO",
    "Italian Coffee": r"ITALIAN COFFEE", "Tim Hortons": r"TIM HORTONS", "Juan Valdez": r"JUAN VALDEZ",
    "Oxxo": r"\bOXXO\b", "7-Eleven": r"7[ -]?ELEVEN", "Circle K": r"CIRCLE K|CIRCULO K",
    "Farmacias Similares": r"FARMACIAS? SIMILARES|DR\.? SIMI", "Farmacias del Ahorro": r"FARMACIAS? DEL AHORRO",
    "Farmacia Guadalajara": r"FARMACIAS? GUADALAJARA", "Chedraui": r"CHEDRAUI", "Walmart": r"WALMART|WAL-MART",
    "Bodega Aurrera": r"BODEGA AURRERA", "Domino's": r"DOMINO", "Little Caesars": r"LITTLE CAESAR",
    "KFC": r"\bKFC\b|KENTUCKY", "Burger King": r"BURGER KING", "Subway": r"\bSUBWAY\b",
    "Sanborns": r"SANBORNS", "Vips": r"\bVIPS\b", "Smart Fit": r"SMART ?FIT", "Krispy Kreme": r"KRISPY",
}
COFFEE_NAME = r"CAFE|CAFÉ|COFFEE|STARBUCKS|CIELITO|PUNTA DEL CIELO|ITALIAN COFFEE|TIM HORTONS|JUAN VALDEZ|BARISTA|ESPRESSO"
WORKERS = {"0 a 5 personas": 3, "6 a 10 personas": 8, "11 a 30 personas": 20, "31 a 50 personas": 40,
           "51 a 100 personas": 75, "101 a 250 personas": 175, "251 y más personas": 300}
TRANSIT_CODES = {"485114": "metro", "485113": "trolley_lightrail", "485115": "brt"}
OFFICE_SECTORS = ("51", "52", "53", "54", "55", "56", "93")

def category(code: str) -> str:
    if code == "722515": return "cafe"
    if code.startswith("7225"): return "food"
    if code.startswith("7224"): return "bar"
    if code.startswith("4621") or code == "462112": return "grocery_big"
    if code.startswith("461"): return "food_retail"
    if code.startswith("46"): return "retail"
    if code.startswith("7211"): return "hotel"
    if code.startswith("712") or code.startswith("7111") or code.startswith("7131"): return "culture"
    if code.startswith("6113") or code.startswith("6112"): return "higher_ed"
    if code.startswith("611"): return "school"
    if code.startswith("622") or code.startswith("621"): return "health"
    if code.startswith("7139"): return "fitness_leisure"
    if code[:2] in OFFICE_SECTORS: return "office"
    return "other"

def _csv_from_zip(zpath: Path, member_regex: str, **kw) -> pd.DataFrame:
    with zipfile.ZipFile(zpath) as z:
        name = next(n for n in z.namelist() if re.search(member_regex, n))
        with z.open(name) as f:
            return pd.read_csv(io.TextIOWrapper(f, encoding="latin-1"), dtype=str, **kw)

def build_businesses(raw: Path) -> pd.DataFrame:
    cols = ["id", "nom_estab", "codigo_act", "nombre_act", "per_ocu", "nom_vial", "nomb_asent", "tipoCenCom",
            "nom_CenCom", "cod_postal", "cve_mun", "municipio", "ageb", "manzana", "tipoUniEco", "latitud",
            "longitud", "fecha_alta"]
    d = _csv_from_zip(raw / "denue_09_csv.zip", r"conjunto_de_datos/.*\.csv$", usecols=cols)
    d = d.rename(columns={"nom_estab": "name", "codigo_act": "code", "nombre_act": "activity", "nom_vial": "street",
                          "nomb_asent": "colonia", "cve_mun": "mun", "municipio": "alcaldia", "manzana": "mza",
                          "tipoUniEco": "unit_type", "tipoCenCom": "center_type", "nom_CenCom": "center_name"})
    d["lat"] = pd.to_numeric(d.pop("latitud"), errors="coerce"); d["lon"] = pd.to_numeric(d.pop("longitud"), errors="coerce")
    d = d.dropna(subset=["lat", "lon"])
    d = d[d.lat.between(19.0, 19.65) & d.lon.between(-99.4, -98.9)]          # drop mis-geocoded records
    d["cp"] = d.pop("cod_postal").fillna("").str.strip().str.zfill(5)     # DENUE drops the leading zero
    d["workers"] = d.pop("per_ocu").map(WORKERS).fillna(3).astype("int16")
    d["year"] = pd.to_numeric(d.pop("fecha_alta").str[:4], errors="coerce").astype("Int16")
    d["name"] = d["name"].fillna("").str.strip(); d["alcaldia"] = d["alcaldia"].str.strip()
    d["category"] = d["code"].map(category)
    up = d["name"].str.upper()
    d["brand"] = ""
    for b, rx in BRANDS.items():
        m = (d["brand"] == "") & up.str.contains(rx, regex=True)
        d.loc[m, "brand"] = b
    # a Starbucks/Oxxo *office* or warehouse is not a store
    d.loc[d["brand"].ne("") & ~d["code"].str[:2].isin(["46", "72", "71", "81"]), "brand"] = ""
    d["coffee"] = (d["category"] == "cafe") & up.str.contains(COFFEE_NAME, regex=True)
    d["transit"] = d["code"].map(TRANSIT_CODES).fillna("")
    d["h9"] = [h3.latlng_to_cell(a, b, 9) for a, b in zip(d.lat, d.lon)]
    d["h10"] = [h3.latlng_to_cell(a, b, 10) for a, b in zip(d.lat, d.lon)]
    return d.reset_index(drop=True)

def build_blocks(raw: Path, biz: pd.DataFrame) -> pd.DataFrame:
    keep = ["MUN", "NOM_MUN", "AGEB", "MZA", "POBTOT", "P_15YMAS", "GRAPROES", "VIVPAR_HAB", "VPH_AUTOM",
            "VPH_INTER", "PEA", "POCUPADA", "P_18A24", "POB65_MAS"]
    c = _csv_from_zip(raw / "ageb_mza_urbana_09_cpv2020_csv.zip", r"conjunto_de_datos/.*\.csv$", usecols=keep)
    c = c[(c.MZA != "000") & (c.AGEB != "0000")].copy()
    for k in keep[4:]: c[k] = pd.to_numeric(c[k], errors="coerce")       # '*' = suppressed -> NaN
    blk = biz.groupby(["mun", "ageb", "mza"])[["lat", "lon"]].mean().reset_index()
    agb = biz.groupby(["mun", "ageb"])[["lat", "lon"]].mean().reset_index().rename(columns={"lat": "alat", "lon": "alon"})
    c = c.merge(blk, left_on=["MUN", "AGEB", "MZA"], right_on=["mun", "ageb", "mza"], how="left")
    c = c.merge(agb, left_on=["MUN", "AGEB"], right_on=["mun", "ageb"], how="left", suffixes=("", "_a"))
    c["geo"] = np.where(c.lat.notna(), "block", np.where(c.alat.notna(), "ageb", ""))
    c["lat"] = c.lat.fillna(c.alat); c["lon"] = c.lon.fillna(c.alon)
    c = c.dropna(subset=["lat"])
    out = c.rename(columns=str.lower)[["mun", "nom_mun", "ageb", "mza", "lat", "lon", "geo", "pobtot", "p_15ymas",
                                       "graproes", "vivpar_hab", "vph_autom", "vph_inter", "pea", "pocupada",
                                       "p_18a24", "pob65_mas"]].loc[:, lambda x: ~x.columns.duplicated()]
    out["h10"] = [h3.latlng_to_cell(a, b, 10) for a, b in zip(out.lat, out.lon)]
    return out.reset_index(drop=True)

CATS = ["cafe", "food", "bar", "grocery_big", "food_retail", "retail", "hotel", "culture", "higher_ed", "school",
        "health", "fitness_leisure", "office", "other"]

def build_micro(biz: pd.DataFrame, blocks: pd.DataFrame) -> pd.DataFrame:
    g = biz.groupby("h10")
    m = pd.DataFrame({"units": g.size(), "workers": g.workers.sum(),
                      "office_workers": biz[biz.category == "office"].groupby("h10").workers.sum(),
                      "coffee": biz[biz.coffee].groupby("h10").size(),
                      "chain_coffee": biz[biz.coffee & biz.brand.ne("")].groupby("h10").size(),
                      "mall_units": biz[biz.center_type.isin(["CENTRO Y PLAZA COMERCIAL", "EDIFICIO COMERCIAL Y DE SERVICIOS"])].groupby("h10").size(),
                      "market_units": biz[biz.center_type.eq("MERCADO PUBLICO")].groupby("h10").size(),
                      "street_vendors": biz[biz.unit_type.eq("Semifijo")].groupby("h10").size(),
                      "new_units": biz[biz.year >= 2024].groupby("h10").size(),
                      "transit": biz[biz.transit.ne("")].groupby("h10").size()})
    cat = pd.crosstab(biz.h10, biz.category).reindex(columns=CATS, fill_value=0).add_prefix("n_")
    m = m.join(cat, how="outer")
    b = blocks.assign(school_x=blocks.graproes * blocks.p_15ymas.where(blocks.graproes.notna()),
                      p15_w=blocks.p_15ymas.where(blocks.graproes.notna()))
    bg = b.groupby("h10")[["pobtot", "p_15ymas", "school_x", "p15_w", "vivpar_hab", "vph_autom", "vph_inter", "pocupada", "p_18a24"]].sum(min_count=1)
    m = m.join(bg, how="outer").fillna(0)
    m.index.name = "h10"; m = m.reset_index()
    ll = np.array([h3.cell_to_latlng(c) for c in m.h10]); m["lat"], m["lon"] = ll[:, 0], ll[:, 1]
    m["h9"] = [h3.cell_to_parent(c, 9) for c in m.h10]
    # dominant alcaldía / colonia / postal code per micro-cell (for area lookup & spatial CV)
    for col in ["alcaldia", "colonia", "cp"]:
        mode = biz.groupby("h10")[col].agg(lambda s: s.value_counts().index[0] if len(s.dropna()) else "")
        m[col] = m.h10.map(mode).fillna("")
    for c in m.columns:
        if m[c].dtype == float and c not in ("lat", "lon", "school_x"): m[c] = m[c].astype("float32")
    return m

def build_osm(raw: Path, out: Path):
    p = raw / "osm_06000.json"
    if not p.exists(): return
    o = pd.DataFrame(json.load(open(p))).dropna(subset=["lat"])
    def key(t):
        for k in ("shop", "amenity", "tourism", "railway", "highway", "public_transport", "leisure"):
            if k in t: return f"{k}={t[k]}"
        return "other"
    o["key"] = o.tags.apply(key); o["name"] = o.tags.apply(lambda t: t.get("name", "")); o["brand"] = o.tags.apply(lambda t: t.get("brand", ""))
    o[["id", "lat", "lon", "key", "name", "brand"]].to_parquet(out / "osm_pois.parquet")
    s = raw / "osm_streets_06000.json"
    if s.exists():
        st = json.load(open(s)); pd.DataFrame([{"name": r["n"], "coords": json.dumps(r["g"])} for r in st if r.get("n")]).to_parquet(out / "osm_streets.parquet")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", default="data/raw"); ap.add_argument("--out", default="data/store")
    a = ap.parse_args(); raw, out = Path(a.raw), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    biz = build_businesses(raw); print("businesses", len(biz), "brands tagged", (biz.brand != "").sum())
    blocks = build_blocks(raw, biz); print("blocks", len(blocks), "pop", int(blocks.pobtot.sum()), blocks.geo.value_counts().to_dict())
    micro = build_micro(biz, blocks); print("micro-cells", len(micro))
    biz.to_parquet(out / "businesses.parquet"); blocks.to_parquet(out / "blocks.parquet"); micro.to_parquet(out / "micro.parquet")
    build_osm(raw, out)
    json.dump({"source": "INEGI DENUE 05/2026 + Censo 2020 (AGEB/manzana) + OSM 06000", "brands": list(BRANDS)},
              open(out / "manifest.json", "w"), indent=1)

if __name__ == "__main__":
    main()
