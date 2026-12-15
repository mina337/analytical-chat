"""Named zones (travel-time isochrones, radius circles) and routes the agent creates during a conversation.

A zone becomes usable in SQL through `in_zone('<name>', lat, lon)`, a DuckDB function registered on the data layer,
so "coffee shops within a 10-minute drive of X" is an ordinary query. Zones and routes also draw on any map
component that lists them in `layers`."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa

EARTH_RADIUS_M = 6_371_008.8
CIRCLE_VERTICES = 72
COORDINATE_DECIMALS = 6
SQL_FUNCTION = "in_zone"


@dataclass
class Zone:
    name: str
    label: str
    geometry: dict
    origin: tuple[float, float]
    source: str
    details: dict = field(default_factory=dict)
    radius_m: float | None = None

    def summary(self) -> dict:
        west, south, east, north = geometry_bounds(self.geometry)
        return dict(
            zone=self.name, label=self.label, source=self.source, area_km2=round(area_km2(self.geometry), 2),
            bbox=dict(west=west, south=south, east=east, north=north), **self.details,
            use_in_sql=f"where {SQL_FUNCTION}('{self.name}', lat, lon)", use_on_maps=f'"layers": ["{self.name}"]',
        )  # fmt: skip


@dataclass
class Route:
    name: str
    label: str
    coordinates: list[list[float]]
    distance_m: float
    duration_s: float
    stops: list[tuple[float, float]]
    legs: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        return dict(
            route=self.name, label=self.label, distance_km=round(self.distance_m / 1000, 2),
            duration_min=round(self.duration_s / 60, 1), legs=self.legs, use_on_maps=f'"layers": ["{self.name}"]',
        )  # fmt: skip


class ZoneRegistry:
    def __init__(self, db=None):
        self.zones: dict[str, Zone] = {}
        self.routes: dict[str, Route] = {}
        if db is not None:
            db.create_function(SQL_FUNCTION, self._contains_batch, ["VARCHAR", "DOUBLE", "DOUBLE"], "BOOLEAN", type="arrow")

    def add_zone(self, zone: Zone) -> Zone:
        self.zones[zone.name] = zone
        return zone

    def add_route(self, route: Route) -> Route:
        self.routes[route.name] = route
        return route

    def names(self) -> list[str]:
        return sorted([*self.zones, *self.routes])

    def contains(self, name: str, lats, lons) -> np.ndarray:
        if name not in self.zones:
            raise KeyError(f"no zone '{name}'; create one with isochrone or radius_zone first (zones: {sorted(self.zones)})")
        zone, latitudes, longitudes = self.zones[name], np.asarray(lats, dtype=float), np.asarray(lons, dtype=float)
        if zone.radius_m is not None:
            return haversine_m(zone.origin[0], zone.origin[1], latitudes, longitudes) <= zone.radius_m
        return polygon_contains(zone.geometry, latitudes, longitudes)

    def layer_features(self, names: list[str]) -> tuple[list[dict], list[str]]:
        """GeoJSON features for map layers, and the names that match no zone or route."""
        features, unknown = [], []
        for name in names:
            if name in self.zones:
                zone = self.zones[name]
                features.append(_feature(zone.geometry, dict(name=name, kind="zone", label=zone.label, origin=list(zone.origin))))
            elif name in self.routes:
                route = self.routes[name]
                geometry = {"type": "LineString", "coordinates": route.coordinates}
                stops = [list(stop) for stop in route.stops]
                features.append(_feature(geometry, dict(name=name, kind="route", label=route.label, stops=stops)))
            else:
                unknown.append(name)
        return features, unknown

    def _contains_batch(self, names: pa.Array, lats: pa.Array, lons: pa.Array) -> pa.Array:
        """Arrow batches from DuckDB; rows are grouped by zone name so each polygon is tested once per batch."""
        names_list = names.to_pylist()
        latitudes = lats.to_numpy(zero_copy_only=False).astype(float)
        longitudes = lons.to_numpy(zero_copy_only=False).astype(float)
        result = np.zeros(len(names_list), dtype=bool)
        for name in set(names_list) - {None}:
            rows = np.array([index for index, value in enumerate(names_list) if value == name])
            result[rows] = self.contains(name, latitudes[rows], longitudes[rows])
        return pa.array(result)


def haversine_m(lat: float, lon: float, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Great-circle distance in metres from one point to many."""
    lats, lons = np.asarray(lats, dtype=float), np.asarray(lons, dtype=float)
    lat_r, lats_r = math.radians(lat), np.radians(lats)
    half_chord = np.sin((lats_r - lat_r) / 2) ** 2 + math.cos(lat_r) * np.cos(lats_r) * np.sin(np.radians(lons - lon) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(half_chord))


def circle(lat: float, lon: float, radius_m: float) -> dict:
    """A geodesic circle as a GeoJSON polygon, for drawing; membership uses the exact distance."""
    angular = radius_m / EARTH_RADIUS_M
    lat_r, lon_r = math.radians(lat), math.radians(lon)
    ring = []
    for step in range(CIRCLE_VERTICES + 1):
        bearing = 2 * math.pi * step / CIRCLE_VERTICES
        point_lat = math.asin(math.sin(lat_r) * math.cos(angular) + math.cos(lat_r) * math.sin(angular) * math.cos(bearing))
        point_lon = lon_r + math.atan2(
            math.sin(bearing) * math.sin(angular) * math.cos(lat_r), math.cos(angular) - math.sin(lat_r) * math.sin(point_lat)
        )
        ring.append([round(math.degrees(point_lon), COORDINATE_DECIMALS), round(math.degrees(point_lat), COORDINATE_DECIMALS)])
    return {"type": "Polygon", "coordinates": [ring]}


def polygon_contains(geometry: dict, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon for GeoJSON Polygon / MultiPolygon (holes respected); NaN coordinates are outside."""
    inside = np.zeros(len(lats), dtype=bool)
    west, south, east, north = geometry_bounds(geometry)
    candidates = np.flatnonzero((lons >= west) & (lons <= east) & (lats >= south) & (lats <= north))
    if not len(candidates):
        return inside
    x, y = lons[candidates], lats[candidates]
    hits = np.zeros(len(candidates), dtype=bool)
    for polygon in _polygons(geometry):
        in_polygon = _in_ring(polygon[0], x, y)
        for hole in polygon[1:]:
            in_polygon &= ~_in_ring(hole, x, y)
        hits |= in_polygon
    inside[candidates] = hits
    return inside


def geometry_bounds(geometry: dict) -> tuple[float, float, float, float]:
    points = np.array([point for polygon in _polygons(geometry) for point in polygon[0]], dtype=float)
    return float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max())


def area_km2(geometry: dict) -> float:
    """Planar area on a local equirectangular projection; accurate to well under 1% at city scale."""
    total = 0.0
    for polygon in _polygons(geometry):
        total += _ring_area_m2(polygon[0]) - sum(_ring_area_m2(hole) for hole in polygon[1:])
    return total / 1e6


def line_bounds(coordinates: list[list[float]]) -> tuple[float, float, float, float]:
    points = np.asarray(coordinates, dtype=float)
    return float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max())


def _in_ring(ring: list, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    vertices = np.asarray(ring, dtype=float)
    inside = np.zeros(len(x), dtype=bool)
    for (x1, y1), (x2, y2) in itertools.pairwise(vertices):
        crosses = (y1 > y) != (y2 > y)
        if not crosses.any():
            continue
        crossing_x = x1 + (y - y1) * (x2 - x1) / np.where(y2 == y1, np.inf, y2 - y1)
        inside ^= crosses & (x < crossing_x)
    return inside


def _ring_area_m2(ring: list) -> float:
    vertices = np.asarray(ring, dtype=float)
    latitude = math.radians(vertices[:, 1].mean())
    x = np.radians(vertices[:, 0]) * EARTH_RADIUS_M * math.cos(latitude)
    y = np.radians(vertices[:, 1]) * EARTH_RADIUS_M
    return abs(float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]))) / 2


def _polygons(geometry: dict) -> list:
    return geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]


def _feature(geometry: dict, properties: dict) -> dict:
    return {"type": "Feature", "geometry": geometry, "properties": properties}
