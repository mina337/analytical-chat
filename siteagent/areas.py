from __future__ import annotations

import re
from dataclasses import dataclass

import h3
import pandas as pd

from .geo import meters, normalize_text
from .store import DataStore

DEFAULT_RADIUS_M = 800.0
CLUSTER_RING = 2
MIN_CLUSTER_SHARE = 0.15


@dataclass
class Area:
    name: str
    micro: pd.DataFrame
    kind: str

    def center(self) -> tuple[float, float]:
        return float(self.micro.lat.mean()), float(self.micro.lon.mean())


class AreaResolver:
    def __init__(self, store: DataStore):
        self.store = store
        self.columns = store.areas
        self.default_radius = store.region.meters(DEFAULT_RADIUS_M)

    def resolve(self, query: str) -> Area:
        area = self._match(str(query).strip())
        if area.kind in ("postal_code", "neighbourhood"):
            area.micro = main_cluster(area.micro)
        return area

    def businesses_in(self, area: Area) -> pd.DataFrame:
        businesses = self.store.businesses
        if area.kind == "district":
            return businesses[businesses[self.columns.district] == area.name]
        if area.kind == "city":
            return businesses
        inside = businesses[businesses.h10.isin(set(area.micro.h10))]
        if area.kind == "postal_code":
            inside = inside[inside[self.columns.postal_code] == area.name.split()[-1]]
        return inside

    def _match(self, query: str) -> Area:
        matchers = (
            self._match_coordinates,
            self._match_postal_code,
            self._match_city,
            self._match_district,
            self._match_neighbourhood,
            self._match_landmark,
        )
        for matcher in matchers:
            area = matcher(query)
            if area is not None:
                return area
        columns = self.columns
        raise ValueError(
            f"Could not resolve area '{query}'. Try a {columns.postal_code_label}, {columns.neighbourhood_label}, "
            f"{columns.district_label} or 'lat,lon,radius_m'."
        )

    def _match_coordinates(self, query: str) -> Area | None:
        found = re.match(r"^\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\s*(?:,\s*(\d+))?", query)
        if not found:
            return None
        lat, lon = float(found.group(1)), float(found.group(2))
        radius = float(found.group(3) or self.default_radius)
        return Area(f"{radius:.0f} m around {lat:.5f},{lon:.5f}", self._within(lat, lon, radius), "radius")

    def _match_postal_code(self, query: str) -> Area | None:
        if not re.fullmatch(r"\d{4,5}", query):
            return None
        postal_code = query.zfill(5)
        micro = self.store.micro
        selected = micro[micro[self.columns.postal_code] == postal_code]
        return Area(f"{self.columns.postal_code_label} {postal_code}", selected, "postal_code") if len(selected) else None

    def _match_district(self, query: str) -> Area | None:
        micro, normalized, column = self.store.micro, normalize_text(query), self.columns.district
        for district in micro[column].unique():
            name = normalize_text(district)
            if district and (name == normalized or (len(normalized) > 5 and normalized in name)):
                return Area(district, micro[micro[column] == district], "district")
        return None

    def _match_neighbourhood(self, query: str) -> Area | None:
        micro, normalized, column = self.store.micro, normalize_text(query), self.columns.neighbourhood
        names = pd.Series(micro[column].unique())
        normalized_names = names.map(normalize_text)
        hits = names[normalized_names == normalized]
        if not len(hits):
            pattern = r"\b" + re.escape(normalized) + r"\b"
            hits = names[normalized_names.str.contains(pattern, regex=True)]
        if not len(hits):
            return None
        label = self.columns.neighbourhood_label
        return Area(f"{query.title()} ({len(hits)} {_plural(label, len(hits))})", micro[micro[column].isin(hits)], "neighbourhood")

    def _match_city(self, query: str) -> Area | None:
        region = self.store.region
        return Area(region.name, self.store.micro, "city") if normalize_text(query) in region.city_aliases else None

    def _match_landmark(self, query: str) -> Area | None:
        names = self.store.businesses.name.str.upper()
        named = self.store.businesses[names.str.contains(re.escape(query.upper()), na=False)]
        if not len(named):
            return None
        lat, lon = named.lat.median(), named.lon.median()
        return Area(f"{self.default_radius:.0f} m around '{query}'", self._within(lat, lon, self.default_radius), "radius")

    def _within(self, lat: float, lon: float, radius: float) -> pd.DataFrame:
        micro = self.store.micro
        return micro[meters(lat, lon, micro.lat, micro.lon) <= radius]


def main_cluster(selection: pd.DataFrame, min_share: float = MIN_CLUSTER_SHARE) -> pd.DataFrame:
    """Keep the contiguous part(s) of an area. DENUE has mis-keyed postal codes and colonia names that scatter
    a few records kilometres away; they must not become candidates."""
    if len(selection) < 3:
        return selection
    units_by_cell = selection.groupby("h9").units.sum()
    clusters = sorted(_connected_clusters(set(units_by_cell.index)), key=lambda cells: -units_by_cell[cells].sum())
    largest = units_by_cell[clusters[0]].sum()
    kept = {cell for cells in clusters if units_by_cell[cells].sum() >= min_share * largest for cell in cells}
    return selection[selection.h9.isin(kept)]


def _plural(word: str, count: int) -> str:
    if count == 1:
        return word
    return word[:-1] + "ies" if word.endswith("y") else word + "s"


def _connected_clusters(cells: set[str]) -> list[list[str]]:
    clusters, seen = [], set()
    for start in cells:
        if start in seen:
            continue
        seen.add(start)
        stack, cluster = [start], []
        while stack:
            cell = stack.pop()
            cluster.append(cell)
            for neighbour in h3.grid_disk(cell, CLUSTER_RING):
                if neighbour in cells and neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
        clusters.append(cluster)
    return clusters
