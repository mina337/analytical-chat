"""A2UI v1.0 for dashboards. The agent describes a dashboard as rows of components, each backed by a SQL query;
`compile_dashboard` runs the queries and emits standard A2UI messages (createSurface, updateComponents,
updateDataModel). Components form a flat adjacency list; numbers live only in the data model and reach text
through `${/path}` bindings, so every figure on screen comes from a query. Work several components share goes in a
named query, computed once and read by each component as a table. `Surface` reads the messages back for any renderer."""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal

import numpy as np
import pandas as pd

from .geometry import DEFAULT_HEX_RESOLUTION, HEX_AGGREGATES, HEX_RESOLUTIONS, GeometryRegistry, hex_features
from .zones import ZoneRegistry

A2UI_VERSION = "1.0"
CATALOG_ID = "urn:analytical-chat:a2ui:analytics-catalog:v1"
DATA_COMPONENTS = {"kpi", "chart", "table", "map"}
MAP_COLUMNS = {"points": ("lat", "lon", "color", "size", "label"), "areas": ("value", "color", "label"), "hex": ("value",)}
COMPONENT_TYPES = DATA_COMPONENTS | {"text", "insight"}
CHART_KINDS = ["bar", "hbar", "line", "area", "donut", "pie", "scatter", "histogram", "treemap"]
MAP_KINDS = ["points", "areas", "hex"]
FORMATS = ["number", "integer", "compact", "percent", "currency", "text"]
TONES = ["info", "positive", "warning", "risk"]
MAX_ROWS = {"chart": 2000, "table": 50, "map": 5000, "kpi": 1, "hex": 500000, "overlay": 2000}
PREVIEW_ROWS = 5
BINDING = re.compile(r"\$\{([^}]+)\}")
SAFE_ID = re.compile(r"[^a-z0-9_]+")
SCORE_WORDS = re.compile(r"(?:^|_)(score|index|rating|weighted|composite|fit|probability|propensity|stay_in_top)(?:_|$)")
EXPLAINED_COMPONENTS = ("chart", "table", "map", "kpi")
EXPLAIN_TEXT_FIELDS = ("formula", "example", "notes")
EXPLAIN_SCHEMA = {
    "type": "object",
    "description": "how a computed score or index is calculated; shown under the component. Required once per dashboard for "
    "every score-like value it shows (score, index, rating, fit, probability…)",
    "required": ["formula", "terms"],
    "properties": {
        "title": {"type": "string", "description": "default 'How the score is calculated'"},
        "formula": {"type": "string", "description": "the formula in plain notation, e.g. score = 100 × (0.30 × P(workers) + …)"},
        "terms": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["term", "meaning"],
                "properties": {"term": {"type": "string"}, "meaning": {"type": "string"}, "weight": {"type": "string"}},
            },
            "description": "each symbol in the formula: what it measures, over what area or population, and its weight",
        },
        "example": {"type": "string", "description": "the formula worked through for one row, with ${/data/...} bindings for every number"},
        "notes": {"type": "string", "description": "scale and how to read it (e.g. 0–100, relative to the other candidates)"},
    },
}

COMPONENT_SCHEMA = {
    "type": "object",
    "required": ["id", "type"],
    "properties": {
        "id": {"type": "string", "description": "snake_case, unique; KPI values bind as /kpi/<id>, query rows as /data/<id>"},
        "type": {"type": "string", "enum": sorted(COMPONENT_TYPES)},
        "title": {"type": "string"},
        "caption": {"type": "string", "description": "one line under the component; may use ${...} bindings"},
        "sql": {"type": "string", "description": "read-only query; required for kpi, chart, table, map"},
        "format": {"type": "string", "enum": FORMATS, "description": "kpi value format; percent expects a 0–1 share"},
        "kind": {
            "type": "string",
            "enum": CHART_KINDS + MAP_KINDS,
            "description": f"chart: one of {CHART_KINDS}; map: points (default) | areas (outlines of named areas) | hex (H3 cells)",
        },
        "x": {"type": "string", "description": "chart: category / time column"},
        "y": {"type": "string", "description": "chart: value column"},
        "color": {"type": "string", "description": "chart/map: optional series column (≤ 8 series)"},
        "size": {"type": "string", "description": "map: optional size column"},
        "lat": {"type": "string"},
        "geometry": {
            "type": "string",
            "description": "areas map or chart map_view: which named area set to draw (inferred from the columns if omitted)",
        },
        "value": {"type": "string", "description": "areas/hex map: the numeric column that sets each shape's colour"},
        "label": {"type": "string", "description": "map: the column that names each point or area in hover popups"},
        "resolution": {
            "type": "integer",
            "minimum": 5,
            "maximum": 11,
            "description": "hex map: H3 resolution, 8 city-wide, 9 borough, 10 neighbourhood",
        },
        "agg": {
            "type": "string",
            "enum": list(HEX_AGGREGATES),
            "description": "hex map: how value is combined per cell (default sum; count if no value)",
        },
        "overlay_sql": {
            "type": "string",
            "description": "map: optional read-only query of points (lat, lon, optional layer/label) drawn on top",
        },
        "map_view": {"type": "boolean", "description": "chart over named areas: adds a Map tab showing the same rows as area outlines"},
        "layers": {
            "type": "array",
            "items": {"type": "string"},
            "description": "map: names of zones (isochrone, radius_zone) and routes (directions) to draw under the data",
        },
        "lon": {"type": "string"},
        "text": {"type": "string", "description": "text/insight markdown with ${/kpi/<id>} or ${/data/<id>/0/<column>} bindings"},
        "tone": {"type": "string", "enum": TONES},
        "explain": EXPLAIN_SCHEMA,
        "width": {"type": "number", "description": "relative width inside its row (default 1)"},
    },
}
NAMED_QUERY_SCHEMA = {
    "type": "object",
    "required": ["id", "sql"],
    "properties": {
        "id": {"type": "string", "description": "snake_case table name the components' SQL reads, e.g. scored_cells"},
        "sql": {"type": "string", "description": "read-only query computed once, before the components; may read earlier queries"},
        "description": {"type": "string"},
    },
}
DASHBOARD_SCHEMA = {
    "type": "object",
    "required": ["title", "rows"],
    "properties": {
        "question": {"type": "string", "description": "the user's question, verbatim; shown as the dashboard's main header"},
        "title": {"type": "string", "description": "the headline: the answer, not the topic; may use ${...} bindings"},
        "subtitle": {"type": "string", "description": "scope and source"},
        "queries": {
            "type": "array",
            "items": NAMED_QUERY_SCHEMA,
            "description": "shared work (a catchment, a score) computed once; components then select from it by id",
        },
        "rows": {"type": "array", "items": {"type": "array", "items": COMPONENT_SCHEMA, "minItems": 1, "maxItems": 4}},
    },
}


@dataclass
class CompiledDashboard:
    messages: list[dict]
    errors: list[str] = field(default_factory=list)
    preview: dict = field(default_factory=dict)


def compile_dashboard(
    spec: dict, run_query, geometry: GeometryRegistry | None = None, zones: ZoneRegistry | None = None,
    materialize=None, surface_id: str = "dashboard",
) -> CompiledDashboard:  # fmt: skip
    """`run_query(sql, limit)` returns a DataFrame or raises; `materialize(id, sql)` stores a named query as a table.
    Failures become errors, never exceptions."""
    errors: list[str] = []
    warnings: list[str] = []
    model: dict = {"kpi": {}, "data": {}, "geo": {}, "overlay": {}, "layers": {}, "maps": {}}
    model["queries"] = _run_named_queries(spec.get("queries") or [], materialize, errors)
    timer = QueryTimer(run_query)
    run_query = timer
    components = _header(spec)
    row_ids = []
    seen: set[str] = set()
    for row_index, row in enumerate(spec.get("rows", [])):
        child_ids = []
        for raw in row:
            component = _with_clean_id(raw, seen)
            timer.current = component["id"]
            problem = _shape_problem(component)
            if problem:
                errors.append(f"{component['id']}: {problem}")
                continue
            if component["type"] in DATA_COMPONENTS and not _load_data(component, run_query, model, errors):
                continue
            if not _load_geometry(component, run_query, geometry, model, errors):
                continue
            if not _load_layers(component, zones, model, errors):
                continue
            components.append(_a2ui_component(component))
            child_ids.append(component["id"])
        if child_ids:
            row_ids.append(f"row_{row_index}")
            components.append({"id": f"row_{row_index}", "component": "Row", "children": child_ids})
    components[0]["children"] += row_ids
    if geometry and any(_wants_context(component) for component in components):
        model["geo"]["_context"] = geometry.context()
    messages = [
        {"version": A2UI_VERSION, "createSurface": {"surfaceId": surface_id, "catalogId": CATALOG_ID}},
        {"version": A2UI_VERSION, "updateComponents": {"surfaceId": surface_id, "components": components}},
        {"version": A2UI_VERSION, "updateDataModel": {"surfaceId": surface_id, "path": "/", "value": model}},
    ]
    surface = Surface(messages)
    errors.extend(surface.binding_errors())
    warnings.extend(unexplained_scores(surface))
    return CompiledDashboard(messages, errors, {**_preview(surface), "query_ms": timer.milliseconds, "warnings": warnings})


def unexplained_scores(surface: Surface) -> list[str]:
    """Score-like values a dashboard shows without any component explaining how they are calculated."""
    shown: dict[str, list[str]] = {}
    explained: set[str] = set()
    for component_id, component in surface.components.items():
        columns = _shown_columns(surface, component)
        for column in columns:
            shown.setdefault(column, []).append(component_id)
        if component.get("explain"):
            explained.update(columns)
    return [
        f"{', '.join(ids)}: '{column}' is a computed score; add explain (formula, terms with weights, a worked example with "
        "bindings) to one component that shows it"
        for column, ids in shown.items()
        if SCORE_WORDS.search(column.lower()) and column not in explained
    ]


def _shown_columns(surface: Surface, component: dict) -> set[str]:
    kind = component["component"]
    if kind == "Chart":
        return {component[key] for key in ("y",) if component.get(key)}
    if kind == "Map":
        return {component[key] for key in ("value", "size") if component.get(key)}
    if kind == "DataTable":
        rows = surface.resolve(component.get("data")) or []
        return set(rows[0]) if rows else set()
    if kind == "Kpi":
        return {component["id"]}
    return set()


class QueryTimer:
    """Wraps run_query and adds up the time each component's queries take, so slow dashboards show where time goes."""

    def __init__(self, run_query):
        self._run_query = run_query
        self.current = ""
        self.milliseconds: dict[str, int] = {}

    def __call__(self, sql: str, limit: int):
        started = time.perf_counter()
        try:
            return self._run_query(sql, limit)
        finally:
            elapsed = round(1000 * (time.perf_counter() - started))
            self.milliseconds[self.current] = self.milliseconds.get(self.current, 0) + elapsed


class Surface:
    """Reads A2UI messages into a component map and a data model, and resolves bound values."""

    def __init__(self, messages: list[dict]):
        self.components: dict[str, dict] = {}
        self.model: dict = {}
        self.catalog_id = ""
        for message in messages:
            self._apply(message)
        self.formats = {
            f"/kpi/{component_id}": component.get("format", "number")
            for component_id, component in self.components.items()
            if component["component"] == "Kpi"
        }

    @property
    def root(self) -> dict:
        return self.components["root"]

    def children(self, component: dict) -> list[dict]:
        return [self.components[child] for child in component.get("children", []) if child in self.components]

    def resolve(self, value):
        if isinstance(value, dict) and "@path" in value:
            return self.lookup(value["@path"])
        if isinstance(value, dict) and value.get("@call") == "formatString":
            return self.interpolate(value["args"]["value"])
        return value

    def frame(self, component: dict) -> pd.DataFrame:
        return pd.DataFrame(self.resolve(component.get("data")) or [])

    def features(self, component: dict) -> list[dict]:
        return self.resolve(component.get("geometry")) or []

    def context(self, component: dict) -> list[dict]:
        try:
            return self.resolve(component.get("context")) or []
        except KeyError:
            return []

    def overlay(self, component: dict) -> pd.DataFrame:
        return pd.DataFrame(self.resolve(component.get("overlay")) or [])

    def layers(self, component: dict) -> list[dict]:
        return self.resolve(component.get("layers")) or []

    def text(self, value) -> str:
        resolved = self.resolve(value)
        return "" if resolved is None else str(resolved)

    def kpi_text(self, component: dict) -> str:
        return format_value(self.resolve(component["value"]), component.get("format", "number"))

    def lookup(self, pointer: str):
        node = self.model
        for part in [segment for segment in pointer.strip("/").split("/") if segment]:
            if isinstance(node, list) and part.isdigit() and int(part) < len(node):
                node = node[int(part)]
            elif isinstance(node, dict) and part in node:
                node = node[part]
            else:
                raise KeyError(pointer)
        return node

    def interpolate(self, template: str) -> str:
        return BINDING.sub(lambda match: self._binding_text(match.group(1)), template)

    def binding_errors(self) -> list[str]:
        errors = []
        for component_id, component in self.components.items():
            explain = component.get("explain") or {}
            values = [component.get(key) for key in ("text", "caption")] + [explain.get(key) for key in EXPLAIN_TEXT_FIELDS]
            for value in values:
                if isinstance(value, dict) and value.get("@call") == "formatString":
                    errors.extend(
                        f"{component_id}: binding ${{{binding}}} does not resolve"
                        for binding in BINDING.findall(value["args"]["value"])
                        if not self._resolves(binding)
                    )
        return errors

    def _apply(self, message: dict) -> None:
        if "createSurface" in message:
            self.catalog_id = message["createSurface"].get("catalogId", "")
        elif "updateComponents" in message:
            self.components.update({component["id"]: component for component in message["updateComponents"]["components"]})
        elif "updateDataModel" in message:
            update = message["updateDataModel"]
            if update.get("path", "/") in ("/", ""):
                self.model = update["value"]
            else:
                _set_pointer(self.model, update["path"], update["value"])

    def _binding_text(self, binding: str) -> str:
        pointer, _, wanted_format = binding.partition("|")
        pointer = pointer.strip()
        try:
            value = self.lookup(pointer)
        except KeyError:
            return f"⟨{pointer}⟩"
        return format_value(value, wanted_format.strip() or self.formats.get(pointer, "number"))

    def _resolves(self, binding: str) -> bool:
        try:
            self.lookup(binding.partition("|")[0].strip())
            return True
        except KeyError:
            return False


def format_value(value, kind: str = "number") -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    if isinstance(value, str) or kind == "text" or not isinstance(value, (int, float)):
        return str(value)
    if kind == "percent":
        return f"{value * 100:.1f}%"
    if kind == "currency":
        return f"${value:,.0f}" if abs(value) >= 100 else f"${value:,.2f}"
    if kind == "compact":
        return _compact(value)
    if kind == "integer" or float(value).is_integer():
        return f"{round(value):,}"
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:,.2f}".rstrip("0").rstrip(".")


def to_json(messages: list[dict]) -> str:
    """JSONL, one A2UI message per line, as it would stream to a client."""
    return "\n".join(json.dumps(message, ensure_ascii=False, default=str) for message in messages)


def _run_named_queries(queries: list[dict], materialize, errors: list[str]) -> dict:
    """Each named query runs once, in order, so later ones and every component can select from it by id."""
    if queries and materialize is None:
        errors.append("queries: named queries are not supported by this data layer")
        return {}
    results = {}
    for query in queries:
        query_id = str(query.get("id", ""))
        try:
            results[query_id] = dict(sql=query["sql"], description=query.get("description", ""), **materialize(query_id, query["sql"]))
        except Exception as error:
            errors.append(f"queries/{query_id}: {type(error).__name__}: {error}")
    return results


def _header(spec: dict) -> list[dict]:
    """With a question, the question leads (h1) and the title answers it (h2); without one the title is the h1."""
    question = str(spec.get("question") or "").strip()
    children = ["question", "title"] if question else ["title"]
    components = [
        {"id": "root", "component": "Column", "children": children},
        {"id": "title", "component": "Text", "variant": "h2" if question else "h1", "text": _bound_text(spec.get("title", "Dashboard"))},
    ]
    if question:
        components.append({"id": "question", "component": "Text", "variant": "question", "text": question})
    if spec.get("subtitle"):
        children.append("subtitle")
        components.append({"id": "subtitle", "component": "Text", "variant": "caption", "text": _bound_text(spec["subtitle"])})
    return components


def _with_clean_id(raw: dict, seen: set[str]) -> dict:
    component = dict(raw)
    base = SAFE_ID.sub("_", str(component.get("id") or component.get("type", "item")).lower()).strip("_") or "item"
    if base in ("root", "question", "title", "subtitle") or base.startswith("row_"):
        base = f"c_{base}"
    candidate, suffix = base, 2
    while candidate in seen:
        candidate, suffix = f"{base}_{suffix}", suffix + 1
    seen.add(candidate)
    component["id"] = candidate
    return component


def _shape_problem(component: dict) -> str | None:
    kind = component.get("type")
    if kind not in COMPONENT_TYPES:
        return f"unknown type '{kind}' (use one of {sorted(COMPONENT_TYPES)})"
    if kind in DATA_COMPONENTS and not component.get("sql"):
        return "needs sql"
    if kind == "chart" and not component.get("x"):
        return "chart needs x"
    if kind in ("text", "insight") and not component.get("text"):
        return "needs text"
    if kind == "map":
        return _map_shape_problem(component)
    return None


def _map_shape_problem(component: dict) -> str | None:
    map_kind = component.get("kind", "points")
    if map_kind not in MAP_KINDS:
        return f"map kind must be one of {MAP_KINDS}, got '{map_kind}'"
    if map_kind == "hex" and int(component.get("resolution", DEFAULT_HEX_RESOLUTION)) not in HEX_RESOLUTIONS:
        return f"hex resolution must be within {HEX_RESOLUTIONS.start}–{HEX_RESOLUTIONS.stop - 1}"
    if component.get("agg", "sum") not in HEX_AGGREGATES:
        return f"agg must be one of {list(HEX_AGGREGATES)}"
    return None


def _load_data(component: dict, run_query, model: dict, errors: list[str]) -> bool:
    kind, component_id = component["type"], component["id"]
    try:
        frame = run_query(component["sql"], MAX_ROWS["hex" if _map_kind(component) == "hex" else kind])
    except Exception as error:
        errors.append(f"{component_id}: {type(error).__name__}: {error}")
        return False
    if frame.empty:
        errors.append(f"{component_id}: query returned no rows")
        return False
    missing = [column for column in _referenced_columns(component) if column not in frame.columns]
    if missing:
        errors.append(f"{component_id}: columns {missing} not in query result {list(frame.columns)}")
        return False
    if kind == "kpi":
        column = "value" if "value" in frame.columns else frame.columns[0]
        model["kpi"][component_id] = _plain(frame[column].iloc[0])
    elif _map_kind(component) == "hex":
        if "h3" not in frame.columns and not {"lat", "lon"} <= set(frame.columns):
            errors.append(f"{component_id}: a hex map needs lat and lon columns (or an h3 cell column), got {list(frame.columns)}")
            return False
        if len(frame) >= MAX_ROWS["hex"]:
            errors.append(
                f"{component_id}: hex map query hit {MAX_ROWS['hex']:,} rows; filter it or pre-aggregate (e.g. from a grid table)"
            )
            return False
        resolution = int(component.get("resolution", DEFAULT_HEX_RESOLUTION))
        rows, features = hex_features(frame, resolution, component.get("value"), component.get("agg", "sum"))
        model["data"][component_id], model["geo"][component_id] = rows, features
        model["maps"][component_id] = dict(kind="hex", resolution=resolution, cells=len(rows), points=len(frame))
    else:
        model["data"][component_id] = _records(frame)
    return True


def _load_geometry(component: dict, run_query, geometry: GeometryRegistry | None, model: dict, errors: list[str]) -> bool:
    """Area outlines for an areas map or a chart's map tab, and the optional overlay points of any map."""
    component_id = component["id"]
    wants_areas = _map_kind(component) == "areas" or (component["type"] == "chart" and component.get("map_view"))
    if wants_areas and not _attach_areas(component, geometry, model, errors):
        return False
    if component["type"] == "map" and component.get("overlay_sql"):
        try:
            overlay = run_query(component["overlay_sql"], MAX_ROWS["overlay"])
        except Exception as error:
            errors.append(f"{component_id}: overlay_sql: {type(error).__name__}: {error}")
            return False
        if not {"lat", "lon"} <= set(overlay.columns):
            errors.append(f"{component_id}: overlay_sql must return lat and lon columns, got {list(overlay.columns)}")
            return False
        model["overlay"][component_id] = _records(overlay)
    return True


def _load_layers(component: dict, zones: ZoneRegistry | None, model: dict, errors: list[str]) -> bool:
    """Zones and routes the agent made earlier in the conversation, drawn under a map's data."""
    names = component.get("layers") or []
    if not names or component["type"] != "map":
        return True
    features, unknown = zones.layer_features(names) if zones else ([], names)
    if unknown:
        available = zones.names() if zones else []
        errors.append(f"{component['id']}: no zone or route named {unknown}; create it first (available: {available})")
        return False
    model["layers"][component["id"]] = features
    model["maps"].setdefault(component["id"], {"kind": _map_kind(component)})["layers"] = names
    return True


def _attach_areas(component: dict, geometry: GeometryRegistry | None, model: dict, errors: list[str]) -> bool:
    component_id, rows = component["id"], model["data"][component["id"]]
    available = sorted(geometry.areas) if geometry else []
    name = component.get("geometry") or (geometry.infer(list(rows[0])) if geometry else None)
    if name not in available:
        wanted = f"'{name}'" if name else "matching these columns"
        errors.append(f"{component_id}: no area geometry {wanted} for columns {list(rows[0])}; available: {available}")
        return False
    match = geometry.match(name, rows)
    if not match.features:
        errors.append(f"{component_id}: none of {len(rows)} rows matched a '{name}' area on {match.keys}; sample: {match.unmatched}")
        return False
    model["geo"][component_id] = match.features
    model["maps"][component_id] = dict(kind="areas", geometry=name, keys=match.keys, matched=len(match.features), unmatched=match.unmatched)
    return True


def _a2ui_component(component: dict) -> dict:
    kind, component_id = component["type"], component["id"]
    common = {"id": component_id, "weight": float(component.get("width", 1))}
    optional = {key: component[key] for key in ("title",) if component.get(key)}
    if component.get("caption"):
        optional["caption"] = _bound_text(component["caption"])
    if component.get("explain") and kind in EXPLAINED_COMPONENTS:
        optional["explain"] = _explain(component["explain"])
    data = {"@path": f"/data/{component_id}"}
    if kind == "kpi":
        return {**common, "component": "Kpi", "label": component.get("title", component_id), "value": {"@path": f"/kpi/{component_id}"},
                "format": component.get("format", "number"), **_without(optional, "title")}  # fmt: skip
    if kind == "chart":
        encodings = {key: component[key] for key in ("x", "y", "color") if component.get(key)}
        if component.get("map_view"):
            encodings.update(views=["chart", "map"], geometry={"@path": f"/geo/{component_id}"}, context={"@path": "/geo/_context"})
        return {**common, "component": "Chart", "kind": component.get("kind", "bar"), "data": data, **encodings, **optional}
    if kind == "table":
        return {**common, "component": "DataTable", "data": data, **optional}
    if kind == "map":
        return {**common, "component": "Map", "kind": _map_kind(component), "data": data, **_map_encodings(component), **optional}
    if kind == "insight":
        return {**common, "component": "Insight", "tone": component.get("tone", "info"), "text": _bound_text(component["text"]), **optional}
    return {**common, "component": "Text", "variant": "body", "text": _bound_text(component["text"]), **optional}


def _explain(explain: dict) -> dict:
    terms = [dict(term=str(term.get("term", "")), meaning=str(term.get("meaning", "")), weight=str(term.get("weight", "")))
             for term in explain.get("terms", []) if isinstance(term, dict)]  # fmt: skip
    texts = {key: _bound_text(str(explain[key])) for key in EXPLAIN_TEXT_FIELDS if explain.get(key)}
    return dict(title=explain.get("title") or "How the score is calculated", terms=terms, **texts)


def _map_encodings(component: dict) -> dict:
    component_id, map_kind = component["id"], _map_kind(component)
    encodings = {key: component[key] for key in ("color", "size", "label") if component.get(key)}
    if map_kind == "points":
        encodings.update(lat=component.get("lat", "lat"), lon=component.get("lon", "lon"))
    else:
        encodings.update(value=component.get("value") or "count", geometry={"@path": f"/geo/{component_id}"})
    if component.get("overlay_sql"):
        encodings["overlay"] = {"@path": f"/overlay/{component_id}"}
    if component.get("layers"):
        encodings["layers"] = {"@path": f"/layers/{component_id}"}
    encodings["context"] = {"@path": "/geo/_context"}
    return encodings


def _wants_context(component: dict) -> bool:
    return component.get("component") == "Map" or "map" in component.get("views", [])


def _map_kind(component: dict) -> str | None:
    return component.get("kind", "points") if component["type"] == "map" else None


def _records(frame: pd.DataFrame) -> list[dict]:
    return [{key: _plain(value) for key, value in row.items()} for row in frame.to_dict("records")]


def _preview(surface: Surface) -> dict:
    """What the agent sees after rendering: KPI values, the head of each dataset and the resolved narrative."""
    datasets = {
        component_id: dict(rows=len(rows), head=rows[:PREVIEW_ROWS]) for component_id, rows in surface.model.get("data", {}).items()
    }
    narrative = {
        component_id: surface.text(component["text"])
        for component_id, component in surface.components.items()
        if component["component"] in ("Insight", "Text")
    }
    kpis = {component_id: format_value(value, surface.formats.get(f"/kpi/{component_id}", "number"))
            for component_id, value in surface.model.get("kpi", {}).items()}  # fmt: skip
    queries = {
        query_id: {key: query[key] for key in ("rows", "columns", "ms")} for query_id, query in surface.model.get("queries", {}).items()
    }
    return dict(kpis=kpis, datasets=datasets, narrative=narrative, maps=surface.model.get("maps", {}), queries=queries)


def _referenced_columns(component: dict) -> list[str]:
    map_kind = _map_kind(component)
    keys = {"chart": ("x", "y", "color"), "map": MAP_COLUMNS.get(map_kind, ())}.get(component["type"], ())
    defaults = {"lat": "lat", "lon": "lon"} if map_kind == "points" else {}
    return [component.get(key) or defaults[key] for key in keys if component.get(key) or key in defaults]


def _bound_text(text: str):
    return {"@call": "formatString", "args": {"value": text}} if "${" in text else text


def _without(mapping: dict, key: str) -> dict:
    return {name: value for name, value in mapping.items() if name != key}


def _plain(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(value) else float(value)
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is pd.NaT or (value is not None and not isinstance(value, (str, int, bool, list, dict)) and pd.isna(value)):
        return None
    return value


def _set_pointer(model: dict, pointer: str, value) -> None:
    parts = [part for part in pointer.strip("/").split("/") if part]
    node = model
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def _compact(value: float) -> str:
    for threshold, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= threshold:
            return f"{value / threshold:.1f}".rstrip("0").rstrip(".") + suffix
    return f"{value:,.0f}"
