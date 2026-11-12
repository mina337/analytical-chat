"""Agent tools. Each returns a ToolResult: `data` is the compact JSON the LLM reasons over; `map`, `table` and
`chart` feed the UI. Tools never raise: errors come back as data so the agent can recover."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from . import charts, map_layers
from .engine import Engine
from .features import FEATURE_LABELS
from .memory import release_memory
from .ranking import FACTORS

NOT_MEASURED = ["rent / real-estate cost", "measured footfall counts", "household income (schooling is the proxy)", "client sales"]
COMPARISON_FIELDS = [
    "corner", "businesses", "daytime_workers", "residents", "coffee_shops", "avg_schooling", "fit_percentile",
    "huff_captured", "huff_cannibalised", "cannibalisation_ratio", "nearest_own_m", "confidence",
]  # fmt: skip
SQL_TABLES = ("businesses", "micro", "blocks")
READ_ONLY_SQL = re.compile(r"(?is)^\s*(with|select)\b")
WRITE_KEYWORDS = re.compile(r"(?i)\b(insert|update|delete|drop|create|alter|copy|attach|install|load|pragma|export)\b")
MAX_SQL_ROWS_FOR_AGENT = 200
DUCKDB_MEMORY_LIMIT = "128MB"


@dataclass
class ToolResult:
    data: Any
    map: list = field(default_factory=list)
    table: pd.DataFrame | None = None
    chart: dict | None = None
    area: Any = None


class Toolbox:
    def __init__(self, engine: Engine | None = None):
        self.engine = engine or Engine()
        self.db = duckdb.connect(config={"memory_limit": DUCKDB_MEMORY_LIMIT, "threads": 1})
        for table in SQL_TABLES:
            path = (self.engine.store_dir / f"{table}.parquet").as_posix()
            self.db.execute(f"create view {table} as select * from read_parquet('{path}')")
        self._tools = {
            "area_profile": self.area_profile,
            "rank_sites": self.rank_sites,
            "find_whitespace": self.find_whitespace,
            "brand_dna": self.brand_dna,
            "profile_site": self.profile_site,
            "compare_sites": self.compare_sites,
            "simulate_opening": self.simulate_opening,
            "lookalikes": self.lookalikes,
            "run_sql": self.run_sql,
            "make_chart": self.make_chart,
            "list_brands": self.list_brands,
        }

    def call(self, name: str, arguments: dict) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult({"error": f"unknown tool {name}"})
        try:
            if arguments.get("brand"):
                arguments["brand"] = self.canonical_brand(arguments["brand"])
            return tool(**arguments)
        except Exception as error:
            return ToolResult({"error": f"{type(error).__name__}: {error}"})
        finally:
            release_memory()

    def canonical_brand(self, brand: str) -> str:
        wanted = _brand_key(brand)
        exact = [known for known in self.engine.brands if _brand_key(known) == wanted]
        partial = [known for known in self.engine.brands if wanted in _brand_key(known)]
        return (exact or partial or [brand])[0]

    def list_brands(self) -> ToolResult:
        return ToolResult(self.engine.brand_store_counts().to_dict())

    def area_profile(self, area: str) -> ToolResult:
        profile = self.engine.area_profile(area)
        resolved = self.engine.resolve_area(area)
        return ToolResult(rounded(profile), map=[map_layers.area_layer(resolved), map_layers.heat_layer(resolved)], area=resolved)

    def rank_sites(self, area: str, brand: str, k: int = 5, min_brand_m: float = 300, weights: dict | None = None) -> ToolResult:
        ranking = self.engine.rank_sites(area, brand, k=int(k), weights=weights, min_brand_m=float(min_brand_m))
        picks = [_pick_summary(pick) for _, pick in ranking["picks"].iterrows()]
        resolved = ranking["area"]
        data = dict(
            area=resolved.name,
            brand=brand,
            weights_used=ranking["weights"],
            candidates=ranking["n_candidates"],
            gated_out=ranking["n_gated"],
            gate=f"no site within {min_brand_m:.0f} m of an existing {brand}",
            picks=picks,
            not_measured=NOT_MEASURED,
        )
        competitors, _ = self.engine.competitor_set(brand)
        layers = [
            map_layers.area_layer(resolved),
            map_layers.candidate_layer(ranking["candidates"]),
            map_layers.competitor_layer(competitors, resolved),
            map_layers.brand_layer(self.engine.store.brand_stores(brand), brand, resolved),
            map_layers.picks_layer(
                "Top picks", [_pick_marker(pick, f"#{pick['rank']} {pick['where']} ({pick['score']})") for pick in picks]
            ),
        ]
        table = pd.DataFrame([{**_without(pick, ("points", "drivers")), **pick["points"]} for pick in picks])
        return ToolResult(data, map=layers, table=table, chart=charts.factor_points_chart(picks), area=resolved)

    def find_whitespace(self, area: str, brand: str, k: int = 8, min_brand_m: float = 800) -> ToolResult:
        result = self.engine.find_whitespace(area, brand, int(k), float(min_brand_m))
        sites = [_whitespace_summary(site) for _, site in result["sites"].iterrows()]
        markers = [
            _pick_marker(site, f"{site['where']} (fit p{site['dna_fit_percentile']}, {site['nearest_own_m']} m from nearest)", rank)
            for rank, site in enumerate(sites, start=1)
        ]
        resolved = result["area"]
        layers = [
            map_layers.area_layer(resolved),
            map_layers.brand_layer(self.engine.store.brand_stores(brand), brand, resolved),
            map_layers.picks_layer("White space", markers),
        ]
        data = dict(area=resolved.name, brand=brand, rule=f"DNA fit high, no {brand} within {min_brand_m:.0f} m", sites=sites)
        return ToolResult(data, map=layers, table=pd.DataFrame(sites), area=resolved)

    def brand_dna(self, brand: str) -> ToolResult:
        trained = self.engine.brand_model(brand)
        coefficients = trained["coefs"].sort_values()
        contrast = trained["contrast"].copy()
        contrast.index = [FEATURE_LABELS[name] for name in contrast.index]
        data = dict(
            brand=brand,
            stores=trained["n_stores"],
            cells_with_store=trained["pos_cells"],
            cells_compared=trained["n_cells"],
            model=trained["kind"],
            spatial_cv_auc=round(trained["auc_spatial_cv"], 3),
            share_of_stores_in_top10pct_cells=round(trained["capture_top10"], 2),
            strongest_positive=[FEATURE_LABELS[name] for name in coefficients.index[::-1][:5]],
            strongest_negative=[FEATURE_LABELS[name] for name in coefficients.index[:4]],
            medians_store_vs_other=rounded(contrast.round(2).to_dict("index")),
        )
        table = contrast.reset_index().rename(columns={"index": "feature"})
        layers = [map_layers.brand_layer(self.engine.store.brand_stores(brand), brand)]
        return ToolResult(data, map=layers, chart=charts.brand_dna_chart(brand, coefficients), table=table)

    def profile_site(self, lat: float, lon: float, brand: str | None = None) -> ToolResult:
        profile = self.engine.profile_site(float(lat), float(lon), brand)
        layers = [
            map_layers.circle_layer("400 m catchment", [dict(lat=lat, lon=lon)]),
            map_layers.picks_layer("Site", [dict(lat=lat, lon=lon, rank=1, label=profile["corner"])]),
        ]
        if brand:
            layers.append(map_layers.brand_layer(self.engine.store.brand_stores(brand), brand))
        return ToolResult(rounded(profile), map=layers)

    def compare_sites(self, points: list, brand: str) -> ToolResult:
        coordinates = [(float(lat), float(lon)) for lat, lon in points]
        comparison = self.engine.compare_sites(coordinates, brand)
        layers = [
            map_layers.circle_layer("Catchments", [dict(lat=lat, lon=lon) for lat, lon in coordinates]),
            map_layers.picks_layer(
                "Sites", [dict(lat=lat, lon=lon, rank=i, label=f"Site {i}") for i, (lat, lon) in enumerate(coordinates, start=1)]
            ),
            map_layers.brand_layer(self.engine.store.brand_stores(brand), brand),
        ]
        site_names = [f"Site {i}" for i in range(1, len(coordinates) + 1)]
        table = pd.DataFrame([_only(site, COMPARISON_FIELDS) for site in comparison["sites"]], index=site_names).T
        data = dict(sites=[_only(site, [*COMPARISON_FIELDS, "drivers"]) for site in comparison["sites"]], overlaps=comparison["overlaps"])
        return ToolResult(rounded(data), map=layers, table=table.reset_index())

    def simulate_opening(self, lat: float, lon: float, brand: str, who: str = "competitor") -> ToolResult:
        result = self.engine.simulate_opening(float(lat), float(lon), brand, who)
        affected = [dict(lat=item["lat"], lon=item["lon"], label=f"{item['store']}: {item['change_pct']}%") for item in result["impact"]]
        layers = [
            map_layers.picks_layer("New opening", [dict(lat=lat, lon=lon, rank=0, label=f"New {who}")]),
            map_layers.points_layer("Affected stores", affected, map_layers.AFFECTED_COLOR, 30),
        ]
        data = dict(
            who=who,
            brand=brand,
            total_change_pct=result.get("total_change_pct"),
            impact=[_without(item, ("lat", "lon")) for item in result["impact"][:10]],
            note=result.get("note"),
        )
        return ToolResult(rounded(data), map=layers, table=pd.DataFrame(result["impact"]))

    def lookalikes(self, brand: str, area: str, ref_lat: float | None = None, ref_lon: float | None = None, k: int = 6) -> ToolResult:
        result = self.engine.lookalikes(brand, area, ref_lat, ref_lon, int(k))
        sites = [_lookalike_summary(site) for _, site in result["sites"].iterrows()]
        markers = [_pick_marker(site, f"{site['where']} (sim {site['similarity']})", rank) for rank, site in enumerate(sites, start=1)]
        reference = [dict(lat=result["ref_lat"], lon=result["ref_lon"], label=result["reference"])]
        layers = [
            map_layers.picks_layer("Lookalikes", markers),
            map_layers.points_layer("Reference", reference, map_layers.REFERENCE_COLOR, 45),
        ]
        return ToolResult(dict(reference=result["reference"], sites=sites), map=layers, table=pd.DataFrame(sites))

    def run_sql(self, sql: str) -> ToolResult:
        query = sql.strip().rstrip(";")
        if not READ_ONLY_SQL.match(query) or WRITE_KEYWORDS.search(query):
            return ToolResult({"error": "Only read-only SELECT/WITH queries are allowed."})
        frame = self.db.execute(query).df()
        data = dict(rows=len(frame), columns=list(frame.columns), result=rounded(frame.head(MAX_SQL_ROWS_FOR_AGENT).to_dict("records")))
        return ToolResult(data, map=map_layers.query_result_layer(frame), table=frame.head(500))

    def make_chart(
        self, sql: str, kind: str, x: str, y: str | None = None, color: str | None = None, title: str | None = None
    ) -> ToolResult:
        query_result = self.run_sql(sql)
        if "error" in query_result.data:
            return query_result
        frame = query_result.table
        data = dict(plotted=True, rows=len(frame), preview=rounded(frame.head(15).to_dict("records")))
        return ToolResult(data, chart=charts.sql_chart(frame, kind, x, y, color, title), table=frame)


def rounded(value, digits: int = 2):
    if isinstance(value, dict):
        return {key: rounded(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(item, digits) for item in value]
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else round(float(value), digits)
    if isinstance(value, np.integer):
        return int(value)
    return value


def _pick_summary(pick: pd.Series) -> dict:
    return dict(
        rank=int(pick["rank"]),
        where=pick.corner,
        colonia=pick.colonia.title(),
        lat=round(pick.lat, 6),
        lon=round(pick.lon, 6),
        score=round(pick.score, 1),
        points={label: round(pick["pts_" + factor], 1) for factor, (label, _) in FACTORS.items()},
        dna_fit_percentile=int(pick.fit_pct * 100),
        huff_captured=int(pick.captured),
        huff_cannibalised=int(pick.cannibalised),
        cannibalisation_ratio=round(pick.cannib_ratio, 2),
        p_stays_top_k=round(pick.p_topk, 2),
        robustness=pick.robustness,
        data_confidence=pick.confidence,
        nearest_own_m=int(pick.dist_own_m),
        competitors_300m=int(pick.competitors_300m),
        drivers=pick.drivers[:3],
    )


def _whitespace_summary(site: pd.Series) -> dict:
    return dict(
        where=site.corner,
        colonia=site.colonia.title(),
        alcaldia=site.alcaldia,
        lat=round(site.lat, 6),
        lon=round(site.lon, 6),
        dna_fit_percentile=int(site.fit_pct * 100),
        nearest_own_m=int(site.dist_own_m),
        whitespace=round(site.whitespace, 2),
    )


def _lookalike_summary(site: pd.Series) -> dict:
    return dict(
        where=site.corner,
        colonia=site.colonia.title(),
        lat=round(site.lat, 6),
        lon=round(site.lon, 6),
        similarity=round(site.similarity, 2),
    )


def _pick_marker(site: dict, label: str, rank: int | None = None) -> dict:
    return dict(lat=site["lat"], lon=site["lon"], rank=site.get("rank", rank) if rank is None else rank, label=label)


def _brand_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _only(record: dict, keys: list[str]) -> dict:
    return {key: record.get(key) for key in keys}


def _without(record: dict, keys: tuple[str, ...]) -> dict:
    return {key: value for key, value in record.items() if key not in keys}
