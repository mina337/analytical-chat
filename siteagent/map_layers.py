"""Renderer-agnostic map layer specs; the UI turns them into pydeck layers."""

from __future__ import annotations

import h3
import pandas as pd

from .areas import Area
from .geo import clean_store_name
from .region import AreaColumns

AREA_FILL = [80, 120, 200, 25]
AREA_LINE = [80, 120, 200, 160]
BRAND_COLOR = [0, 112, 74, 230]
COMPETITOR_COLOR = [220, 90, 60, 150]
AFFECTED_COLOR = [200, 60, 60, 220]
REFERENCE_COLOR = [250, 180, 0, 255]
QUERY_COLOR = [120, 60, 200, 200]
INFRASTRUCTURE_STYLE = {
    "substation": ("Substations ≥138 kV", [250, 170, 0, 230], 140),
    "data_center": ("Data centers", [40, 90, 200, 230], 160),
    "exchange": ("Internet exchange facilities", [150, 50, 190, 230], 200),
    "interchange": ("Freeway exits", [110, 110, 110, 200], 90),
    "intermodal": ("Rail intermodal terminals", [200, 60, 60, 240], 400),
    "airport": ("Commercial airports", [30, 150, 150, 240], 400),
}
INFRASTRUCTURE_MARGIN_DEGREES = 0.05
BRAND_MARGIN_LAT, BRAND_MARGIN_LON = 0.01, 0.011
COMPETITOR_MARGIN_LAT, COMPETITOR_MARGIN_LON = 0.006, 0.007


def area_layer(area: Area) -> dict:
    cells = sorted(set(area.micro.h9))
    polygons = [[[lon, lat] for lat, lon in h3.cell_to_boundary(cell)] for cell in cells]
    return dict(type="polygons", name=f"Area: {area.name}", data=[{"polygon": p} for p in polygons], color=AREA_FILL, line=AREA_LINE)


def heat_layer(area: Area) -> dict:
    return dict(type="heat", name="Business density", data=area.micro[["lat", "lon", "units"]].to_dict("records"), weight="units")


def brand_layer(stores: pd.DataFrame, brand: str, area: Area | None = None) -> dict:
    if area is not None:
        stores = _within_area_box(stores, area, BRAND_MARGIN_LAT, BRAND_MARGIN_LON)
    data = stores[["lat", "lon", "name", "street"]].assign(label=stores.name.map(clean_store_name)).to_dict("records")
    return dict(type="points", name=f"Existing {brand}", data=data, color=BRAND_COLOR, radius=28)


def competitor_layer(competitors: pd.DataFrame, area: Area) -> dict:
    rivals = _within_area_box(competitors[~competitors.own], area, COMPETITOR_MARGIN_LAT, COMPETITOR_MARGIN_LON)
    data = rivals[["lat", "lon"]].assign(label=rivals.name.str.title()).to_dict("records")
    return dict(type="points", name="Competitors", data=data, color=COMPETITOR_COLOR, radius=12)


def candidate_layer(candidates: pd.DataFrame) -> dict:
    data = candidates.assign(hex=candidates.h10)[["hex", "score", "gate", "neighbourhood"]].to_dict("records")
    return dict(type="h3", name="Candidate score", data=data, value="score")


def site_score_layer(sites: pd.DataFrame, limit: int, areas: AreaColumns) -> dict:
    """Site-grid hexagons that pass the gates, coloured by score (the best `limit` of them)."""
    shown = sites[sites.passes_gates].nlargest(limit, "score")
    neighbourhood = shown[areas.neighbourhood]
    labels = neighbourhood.where(neighbourhood != "", "unincorporated") + ", " + shown[areas.district].astype(str)
    data = shown.assign(hex=shown.h8, score=shown.score.round(1), gate="", neighbourhood=labels)[["hex", "score", "gate", "neighbourhood"]]
    return dict(type="h3", name="Site score", data=data.to_dict("records"), value="score")


def infrastructure_layer(points: pd.DataFrame, kind: str, around: pd.DataFrame) -> dict:
    """Infrastructure points of one kind within a margin of the given sites."""
    name, color, radius = INFRASTRUCTURE_STYLE.get(kind, (kind, QUERY_COLOR, 120))
    if kind == "substation":
        points = points[points.kv >= 138]
    margin = INFRASTRUCTURE_MARGIN_DEGREES
    near = points[
        points.lat.between(around.lat.min() - margin, around.lat.max() + margin)
        & points.lon.between(around.lon.min() - margin, around.lon.max() + margin)
    ]
    labels = [f"{label or kind}{f' ({kv:.0f} kV)' if kv else ''}" for label, kv in zip(near.name, near.kv)]
    return points_layer(name, near[["lat", "lon"]].assign(label=labels).to_dict("records"), color, radius)


def picks_layer(name: str, picks: list[dict]) -> dict:
    return dict(type="picks", name=name, data=picks)


def points_layer(name: str, points: list[dict], color: list[int], radius: int) -> dict:
    return dict(type="points", name=name, data=points, color=color, radius=radius)


def circle_layer(name: str, centres: list[dict], radius: int = 400) -> dict:
    return dict(type="circle", name=name, data=centres, radius=radius)


def query_result_layer(frame: pd.DataFrame) -> list[dict]:
    if not ({"lat", "lon"} <= set(frame.columns) and len(frame)):
        return []
    data = frame[["lat", "lon"]].assign(label=frame.iloc[:, 0].astype(str)).head(5000).to_dict("records")
    return [points_layer("Query result", data, QUERY_COLOR, 18)]


def _within_area_box(frame: pd.DataFrame, area: Area, margin_lat: float, margin_lon: float) -> pd.DataFrame:
    lat, lon = area.micro.lat, area.micro.lon
    inside_lat = frame.lat.between(lat.min() - margin_lat, lat.max() + margin_lat)
    inside_lon = frame.lon.between(lon.min() - margin_lon, lon.max() + margin_lon)
    return frame[inside_lat & inside_lon]
