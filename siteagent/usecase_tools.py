"""Agent tools for the non-retail use cases (last-mile station, distribution center, data center). They share one
site grid and one engine (SiteSuitability); only the use case's criteria, weights and gates differ."""

from __future__ import annotations

import pandas as pd

from . import charts, map_layers
from .site_patterns import feature_labels
from .suitability import NO_SITE_GRID, SiteSuitability
from .tool_result import ToolResult, rounded
from .usecases import Criterion, UseCase, use_cases

MAX_CANDIDATE_HEXAGONS = 3000
FACT_COLUMNS = [
    "households_20min", "km_to_interchange", "km_to_intermodal", "km_to_substation", "residents_per_km2", "flood_share", "industrial_share",
]  # fmt: skip
STRONGEST_DRIVERS = 4


class UseCaseTools:
    def __init__(self, suitability: SiteSuitability | None):
        self._suitability = suitability

    def tools(self) -> dict:
        return {
            "rank_locations": self.rank_locations,
            "explain_location": self.explain_location,
            "compare_locations": self.compare_locations,
            "use_case_criteria": self.use_case_criteria,
        }

    @property
    def suitability(self) -> SiteSuitability:
        if self._suitability is None:
            raise ValueError(NO_SITE_GRID)
        return self._suitability

    def rank_locations(self, use_case: str, area: str, k: int = 5, weights: dict | None = None) -> ToolResult:
        ranking = self.suitability.rank(use_case, area, int(k), weights)
        case: UseCase = ranking["use_case"]
        picks = [self._pick_summary(case, pick) for _, pick in ranking["picks"].iterrows()]
        data = dict(
            use_case=case.name,
            area=ranking["area"].name,
            weights_used=rounded(ranking["weights"], 1),
            hexagons=ranking["n_candidates"],
            gated_out=ranking["n_gated"],
            gates=ranking["gate_failures"],
            spacing_km=case.spacing_km,
            picks=picks,
            not_measured=list(case.not_measured),
        )
        layers = [
            map_layers.site_score_layer(ranking["candidates"], MAX_CANDIDATE_HEXAGONS, self.suitability.store.areas),
            *self._landmark_layers(case, ranking["candidates"]),
            map_layers.picks_layer(
                f"Top {case.short_name} sites", [_marker(pick, f"#{pick['rank']} {pick['where']} ({pick['score']})") for pick in picks]
            ),
        ]
        table = pd.DataFrame([{**_without(pick, ("points", "facts", "landmarks")), **pick["points"]} for pick in picks])
        chart = charts.criteria_points_chart(picks, f"Why each {case.short_name} pick scores (points per criterion)")
        return ToolResult(data, map=layers, table=table, chart=chart, area=ranking["area"])

    def explain_location(self, lat: float, lon: float, use_case: str) -> ToolResult:
        explained = self.suitability.explain(float(lat), float(lon), use_case)
        case, site = explained["use_case"], explained["site"]
        data = dict(
            use_case=case.name,
            where=self.suitability.place_name(site),
            lat=float(lat),
            lon=float(lon),
            score=round(float(site.score), 1),
            better_than_share_of_region=round(self.suitability.region_score_percentile(case, float(site.score)), 2),
            points=_points(case, site),
            facts=_facts(case, site),
            market_fit_percentile=_market_fit(site),
            gates=explained["gates"],
            passes_all_gates=bool(site.passes_gates),
            nearest=explained["landmarks"],
        )
        layers = [
            map_layers.picks_layer("Site", [dict(lat=float(lat), lon=float(lon), rank=1, label=data["where"])]),
            *self._landmark_layers(case, site.to_frame().T),
        ]
        return ToolResult(
            rounded(data),
            map=layers,
            chart=charts.criteria_points_chart(
                [dict(rank=1, where=data["where"], points=data["points"])], f"{case.name}: points per criterion"
            ),
        )

    def compare_locations(self, points: list, use_case: str) -> ToolResult:
        coordinates = [(float(lat), float(lon)) for lat, lon in points]
        comparison = self.suitability.compare(coordinates, use_case)
        case = comparison["use_case"]
        sites = []
        for (lat, lon), explained in zip(coordinates, comparison["sites"]):
            site = explained["site"]
            sites.append(
                dict(
                    where=self.suitability.place_name(site),
                    lat=lat,
                    lon=lon,
                    score=round(float(site.score), 1),
                    passes_all_gates=bool(site.passes_gates),
                    failed_gates=[gate["rule"] for gate in explained["gates"] if not gate["passes"]],
                    points=_points(case, site),
                    facts=_facts(case, site),
                    nearest=explained["landmarks"],
                )
            )
        best = max(range(len(sites)), key=lambda i: (sites[i]["passes_all_gates"], sites[i]["score"]))
        data = dict(use_case=case.name, sites=sites, best=best + 1, distances=comparison["distances"])
        markers = [_marker(site, f"Site {i}: {site['where']} ({site['score']})", i) for i, site in enumerate(sites, start=1)]
        table = pd.DataFrame(
            [{"site": i, "where": site["where"], "score": site["score"], **site["facts"]} for i, site in enumerate(sites, start=1)]
        )
        chart = charts.criteria_points_chart(_ranked(sites), f"{case.name}: points per criterion")
        return ToolResult(rounded(data), map=[map_layers.picks_layer("Sites", markers)], table=table, chart=chart)

    def use_case_criteria(self, use_case: str | None = None) -> ToolResult:
        if not use_case:
            cases = use_cases(self.suitability.store.region.key)
            return ToolResult(dict(use_cases={key: case.summary for key, case in cases.items()}))
        described = self.suitability.criteria(use_case)
        case, pattern = described["use_case"], described["pattern"]
        data = dict(
            use_case=case.name,
            summary=case.summary,
            criteria=[_criterion_summary(criterion, described["weights"][criterion.key]) for criterion in case.criteria],
            gates=[gate.label for gate in case.gates],
            picks_at_least_km_apart=case.spacing_km,
        )
        if pattern is None:
            return ToolResult(rounded({**data, "learned_pattern": case.pattern_note or "none"}))
        coefficients = pattern["coefs"].sort_values()
        labels = feature_labels(self.suitability.store.region.key)
        data["learned_pattern"] = dict(
            learned_from=pattern["label"],
            positive_hexagons=pattern["positive_cells"],
            hexagons=pattern["cells"],
            model=pattern["kind"],
            spatial_cv_auc=round(pattern["auc_spatial_cv"], 3),
            share_in_top10pct=round(pattern["capture_top10"], 2),
            more_of=[labels[name] for name in coefficients.index[::-1][:STRONGEST_DRIVERS]],
            less_of=[labels[name] for name in coefficients.index[:STRONGEST_DRIVERS]],
        )
        contrast = pattern["contrast"].rename(index=labels).round(2).reset_index().rename(columns={"index": "feature"})
        return ToolResult(
            rounded(data), table=contrast, chart=charts.pattern_chart(pattern["describes"], coefficients.rename(index=labels))
        )

    def _pick_summary(self, case: UseCase, pick: pd.Series) -> dict:
        return dict(
            rank=int(pick["rank"]),
            where=self.suitability.place_name(pick),
            lat=round(float(pick.lat), 5),
            lon=round(float(pick.lon), 5),
            score=round(float(pick.score), 1),
            points=_points(case, pick),
            facts=_facts(case, pick),
            market_fit_percentile=_market_fit(pick),
            p_stays_top_k=round(float(pick.p_topk), 2),
            robustness=pick.robustness,
            nearest=self.suitability.landmarks_near(float(pick.lat), float(pick.lon), case),
        )

    def _landmark_layers(self, case: UseCase, around: pd.DataFrame) -> list[dict]:
        points = self.suitability.infrastructure
        return [map_layers.infrastructure_layer(points[points.kind == kind], kind, around) for kind in case.landmarks]


def _criterion_summary(criterion: Criterion, weight_pct: float) -> dict:
    summary = dict(key=criterion.key, label=criterion.label, measured_by=criterion.feature, better=criterion.direction)
    summary["weight_pct"] = round(weight_pct, 1)
    if criterion.direction == "near":
        summary["decay_km"] = criterion.scale_km
    return summary


def _ranked(sites: list[dict]) -> list[dict]:
    return [dict(rank=i, where=site["where"], points=site["points"]) for i, site in enumerate(sites, start=1)]


def _market_fit(site: pd.Series) -> int | None:
    return int(site.market_fit * 100) if "market_fit" in site else None


def _points(case: UseCase, site: pd.Series) -> dict:
    return {criterion.label: round(float(site[f"pts_{criterion.key}"]), 1) for criterion in case.criteria}


def _facts(case: UseCase, site: pd.Series) -> dict:
    features = dict.fromkeys([*(criterion.feature for criterion in case.criteria if criterion.feature != "market_fit"), *FACT_COLUMNS])
    return {feature: round(float(site[feature]), 2) for feature in features if feature in site}


def _marker(site: dict, label: str, rank: int | None = None) -> dict:
    return dict(lat=site["lat"], lon=site["lon"], rank=site.get("rank", rank) if rank is None else rank, label=label)


def _without(record: dict, keys: tuple[str, ...]) -> dict:
    return {key: value for key, value in record.items() if key not in keys}
