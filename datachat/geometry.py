"""Map geometry for dashboards: named areas (boroughs, neighbourhoods, postal codes) and H3 hexagon grids.

Areas are declared in the semantic file's [geometries] section, either dissolved from the H3 cells of a table
(no boundary data needed) or read from a GeoJSON file. Dashboards receive plain GeoJSON features, so any
renderer can draw them."""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import h3
import pandas as pd

COORDINATE_DECIMALS = 5
HEX_RESOLUTIONS = range(5, 12)
DEFAULT_HEX_RESOLUTION = 9
HEX_AGGREGATES = ("sum", "mean", "count", "max", "min")
MAX_HEX_CELLS = 5000
UNMATCHED_SAMPLE = 5
CONTEXT_RESOLUTION = 8
MIN_CONTEXT_RING = 40


@dataclass
class AreaSet:
    name: str
    keys: list[str]
    description: str = ""
    table: str = ""
    cell: str = ""
    file: str = ""
    file_property: str = ""
    cell_table: pd.DataFrame | None = field(default=None, repr=False)
    cells_by_key: dict = field(default_factory=dict, repr=False)
    file_shapes: dict | None = field(default=None, repr=False)
    shapes: dict = field(default_factory=dict, repr=False)


@dataclass
class AreaMatch:
    features: list[dict]
    unmatched: list[str]
    keys: list[str]


class GeometryRegistry:
    def __init__(self, semantic: dict, db, data_dir: Path):
        self.db = db
        self.data_dir = Path(data_dir)
        self.areas = {name: _area_set(name, spec) for name, spec in semantic.get("geometries", {}).items()}
        self.context_name = semantic.get("map", {}).get("context")
        self._context: list[dict] | None = None

    def prompt_context(self) -> str:
        if not self.areas:
            return ""
        lines = ["Map geometries (for map kind 'areas' and chart map_view; match on these columns):"]
        lines.extend(
            f"- {area.name}: keys {area.keys}{' — ' + area.description if area.description else ''}" for area in self.areas.values()
        )
        return "\n".join(lines)

    def infer(self, columns: list[str]) -> str | None:
        """The area set whose first key is among the columns, preferring the one that uses most of them."""
        candidates = [area for area in self.areas.values() if area.keys[0] in columns]
        return max(candidates, key=lambda area: sum(key in columns for key in area.keys)).name if candidates else None

    def match(self, name: str, rows: list[dict]) -> AreaMatch:
        """One outline per row, keyed on whichever of the area's key columns the rows carry."""
        area = self.areas[name]
        keys = [key for key in area.keys if rows and key in rows[0]]
        features, unmatched = [], []
        for index, row in enumerate(rows):
            shape = self._shape(area, keys, tuple(_normal(row[key]) for key in keys))
            if shape is None:
                unmatched.append(" / ".join(str(row[key]) for key in keys))
            else:
                features.append(_feature(str(index), shape, row))
        return AreaMatch(features, _sample(unmatched), keys)

    def context(self) -> list[dict]:
        """Coarse outlines of every area in the context set (e.g. all boroughs), drawn faintly behind each map."""
        if self._context is None:
            area = self.areas.get(self.context_name or "")
            self._context = self._coarse_outlines(area) if area and not area.file else []
        return self._context

    def _shape(self, area: AreaSet, keys: list[str], key: tuple) -> dict | None:
        cache_key = (tuple(keys), key)
        if cache_key not in area.shapes:
            area.shapes[cache_key] = self._file_shape(area, key) if area.file else self._dissolved_shape(area, keys, key)
        return area.shapes[cache_key]

    def _dissolved_shape(self, area: AreaSet, keys: list[str], key: tuple) -> dict | None:
        cells = self._cells_by_key(area, keys).get(key)
        return _outer_rings(h3.cells_to_geo(cells)) if cells else None

    def _coarse_outlines(self, area: AreaSet) -> list[dict]:
        outlines = []
        for index, cells in enumerate(self._cells_by_key(area, area.keys[:1]).values()):
            parents = list({h3.cell_to_parent(cell, CONTEXT_RESOLUTION) for cell in cells})
            outlines.append(_feature(f"context_{index}", _without_specks(_outer_rings(h3.cells_to_geo(parents))), {}))
        return outlines

    def _cells_by_key(self, area: AreaSet, keys: list[str]) -> dict[tuple, list[str]]:
        """Cell ids grouped by the normalised values of `keys` (all of the area's key columns, or the first few)."""
        if tuple(keys) not in area.cells_by_key:
            table = self._cell_table(area)
            normal = [table[key].map(_normal) for key in keys]
            groups = table[area.cell].groupby(normal)
            area.cells_by_key[tuple(keys)] = {_as_tuple(key): cells.tolist() for key, cells in groups}
        return area.cells_by_key[tuple(keys)]

    def _cell_table(self, area: AreaSet) -> pd.DataFrame:
        if area.cell_table is None:
            columns = ", ".join(f'"{column}"' for column in [area.cell, *area.keys])
            table = self.db.execute(f'select distinct {columns} from "{area.table}" where "{area.cell}" is not null').df()
            area.cell_table = table[table[area.keys[0]].map(_normal) != ""]
        return area.cell_table

    def _file_shape(self, area: AreaSet, key: tuple) -> dict | None:
        if area.file_shapes is None:
            collection = json.loads((self.data_dir / area.file).read_text())
            area.file_shapes = {_normal(item["properties"].get(area.file_property)): item["geometry"] for item in collection["features"]}
        geometry = area.file_shapes.get(key[0])
        return _rounded(geometry) if geometry else None


def hex_features(frame: pd.DataFrame, resolution: int, value: str | None, aggregate: str) -> tuple[list[dict], list[dict]]:
    """Bins points (or rows that already carry an `h3` cell) into hexagons and aggregates `value` per cell."""
    cells = (
        frame["h3"] if "h3" in frame.columns else [h3.latlng_to_cell(lat, lon, resolution) for lat, lon in zip(frame["lat"], frame["lon"])]
    )
    binned = frame.assign(h3=list(cells))
    measure = value or "count"
    if value:
        grouped = binned.groupby("h3")[value].agg(aggregate if aggregate != "count" else "size")
    else:
        grouped = binned.groupby("h3").size()
    table = grouped.rename(measure).reset_index().assign(points=binned.groupby("h3").size().values)
    table = table.sort_values(measure, ascending=False).head(MAX_HEX_CELLS)
    rows = [{key: _plain_number(item) for key, item in row.items()} for row in table.to_dict("records")]
    features = [_feature(row["h3"], _hexagon(row["h3"]), row) for row in rows]
    return rows, features


def _sample(unmatched: list[str]) -> list[str]:
    extra = len(unmatched) - UNMATCHED_SAMPLE
    return unmatched[:UNMATCHED_SAMPLE] + ([f"… {extra} more"] if extra > 0 else [])


def _hexagon(cell: str) -> dict:
    ring = [[round(lon, COORDINATE_DECIMALS), round(lat, COORDINATE_DECIMALS)] for lat, lon in h3.cell_to_boundary(cell)]
    return {"type": "Polygon", "coordinates": [[*ring, ring[0]]]}


def _feature(feature_id: str, geometry: dict, properties: dict) -> dict:
    return {"type": "Feature", "id": feature_id, "geometry": geometry, "properties": properties}


def _outer_rings(geometry: dict) -> dict:
    """Keeps each polygon's outline and drops holes: gaps inside a dissolved area are cells without data, not real holes."""
    polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    return _rounded({"type": "MultiPolygon", "coordinates": [[polygon[0]] for polygon in polygons]})


def _without_specks(geometry: dict) -> dict:
    """Drops tiny islands (stray cells) from a context outline so it reads as one border, not a scatter of hexagons."""
    polygons = geometry["coordinates"]
    largest = max(len(polygon[0]) for polygon in polygons)
    kept = [polygon for polygon in polygons if len(polygon[0]) >= min(largest, MIN_CONTEXT_RING)]
    return {"type": "MultiPolygon", "coordinates": kept}


def _rounded(geometry: dict) -> dict:
    def walk(node):
        if node and isinstance(node[0], (int, float)):
            return [round(node[0], COORDINATE_DECIMALS), round(node[1], COORDINATE_DECIMALS)]
        return [walk(child) for child in node]

    return {"type": geometry["type"], "coordinates": walk(geometry["coordinates"])}


def _area_set(name: str, spec: dict) -> AreaSet:
    keys = spec.get("keys") or [name]
    return AreaSet(
        name=name, keys=list(keys), description=spec.get("description", ""), table=spec.get("table", ""),
        cell=spec.get("cell", ""), file=spec.get("file", ""), file_property=spec.get("property", keys[0]),
    )  # fmt: skip


def _as_tuple(key) -> tuple:
    return key if isinstance(key, tuple) else (key,)


def _normal(value) -> str:
    """Matches names regardless of case, accents and stray spaces (JUAREZ = Juárez)."""
    text = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode()
    return " ".join(text.casefold().split())


def _plain_number(value):
    return value.item() if hasattr(value, "item") else value
