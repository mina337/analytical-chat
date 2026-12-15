"""The data chat's tools. Each returns a ToolResult whose `data` is what the LLM reads; `dashboard` (A2UI messages)
and `table` feed the UI. Tools never raise: errors come back as data so the agent can fix its query.

Method tools read and run the customer's method files (context/methods); their results become tables too.
Location tools turn places into zones, routes and travel-time tables: `radius_zone` always works; `geocode`,
`isochrone`, `directions` and `travel_times` call the configured maps API and are only offered when one is set up."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .a2ui import DASHBOARD_SCHEMA, compile_dashboard
from .catalog import DataCatalog
from .catalog_search import CatalogSearch
from .context_files import TableContext
from .geometry import GeometryRegistry
from .maps_api import MAX_MATRIX_ELEMENTS, MapsError, MapsProvider
from .methods import MethodLibrary, assumptions_text
from .settings import DataSettings
from .stories import StoryLibrary
from .zones import Route, Zone, ZoneRegistry, circle

MAX_ROWS_FOR_AGENT = 100
MAX_ROWS_FOR_UI = 2000
SEARCH_RESULTS = 12
MAX_RADIUS_M = 50000
MAX_METHOD_INPUT_ROWS = 50000
METHOD_PREVIEW_ROWS = 10
METHOD_TOOLS = ("read_method", "run_method")
STORY_TOOLS = ("list_stories", "refresh_story")
TRAVEL_MODES = ["car", "truck", "walk", "bike", "motorcycle"]
LIVE_MAPS_TOOLS = ("geocode", "isochrone", "directions", "travel_times")
TRAVEL_TABLE_PREFIX = "travel_"
SAFE_NAME = re.compile(r"[^a-z0-9_]+")
NO_MAPS_API = "no maps API is configured ([maps] api_key in config.toml); use radius_zone for straight-line distance"
LOCATION = {"lat": {"type": "number"}, "lon": {"type": "number"}}
STOP = {
    "type": "object",
    "properties": {
        "lat": {"type": "number"},
        "lon": {"type": "number"},
        "label": {"type": "string", "description": "name shown in results"},
    },
    "required": ["lat", "lon"],
}
NAMING = {
    "name": {"type": "string", "description": "snake_case name to refer to it later, e.g. antara_10min_drive"},
    "label": {"type": "string", "description": "human label shown on maps, e.g. '10 min drive from Plaza Antara'"},
}


def tools_for(settings: DataSettings, maps: MapsProvider | None = None) -> DataTools:
    """The tools over the configured data layer, its method files and an optional maps provider."""
    catalog = DataCatalog(settings.data_dir, settings.semantic_file)
    return DataTools(catalog, maps=maps, methods=MethodLibrary(settings.methods_dir), context=TableContext(settings.tables_context_dir),
                     stories=StoryLibrary(settings.stories_dir))  # fmt: skip


@dataclass
class ToolResult:
    data: Any
    dashboard: list[dict] | None = None
    table: pd.DataFrame | None = None
    errors: list[str] = field(default_factory=list)


class DataTools:
    def __init__(
        self,
        catalog: DataCatalog,
        maps: MapsProvider | None = None,
        methods: MethodLibrary | None = None,
        context: TableContext | None = None,
        stories: StoryLibrary | None = None,
    ):
        self.catalog = catalog
        self.maps = maps
        self.context = context or TableContext(None)
        self.stories = stories or StoryLibrary(None)
        self.search_index = CatalogSearch(catalog, self.context)
        self.methods = methods or MethodLibrary(None)
        self.methods.register_functions(catalog.db)
        self.geometry = GeometryRegistry(catalog.semantic, catalog.db, catalog.data_dir)
        self.zones = ZoneRegistry(catalog.db)
        self.travel_tables: list[str] = []
        self.current_question = ""
        self._tools = {
            "list_tables": self.list_tables,
            "search_catalog": self.search_catalog,
            "describe_table": self.describe_table,
            "run_sql": self.run_sql,
            "render_dashboard": self.render_dashboard,
            "read_method": self.read_method,
            "run_method": self.run_method,
            "list_stories": self.list_stories,
            "refresh_story": self.refresh_story,
            "radius_zone": self.radius_zone,
            "geocode": self.geocode,
            "isochrone": self.isochrone,
            "directions": self.directions,
            "travel_times": self.travel_times,
        }

    def specs(self) -> list[dict]:
        """Tool specs for the LLM: live maps tools only when a maps API is configured, method tools only when methods exist."""
        hidden = (() if self.maps else LIVE_MAPS_TOOLS) + (() if self.methods.methods else METHOD_TOOLS)
        hidden += () if self.stories.list() else STORY_TOOLS
        return [spec for spec in TOOL_SPECS if spec["name"] not in hidden]

    def call(self, name: str, arguments: dict) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult({"error": f"unknown tool {name}; available: {sorted(self._tools)}"})
        if name in LIVE_MAPS_TOOLS and self.maps is None:
            return ToolResult({"error": NO_MAPS_API})
        try:
            return tool(**arguments)
        except MapsError as error:
            return ToolResult({"error": f"maps API: {error}"})
        except Exception as error:
            return ToolResult({"error": f"{type(error).__name__}: {error}"})

    def list_tables(self) -> ToolResult:
        return ToolResult(self.catalog.overview())

    def describe_table(self, table: str) -> ToolResult:
        name = table.strip().strip('"').lower()
        if name not in self.catalog.tables:
            return ToolResult({"error": f"no table '{table}'", "tables": list(self.catalog.tables)})
        return ToolResult({**self.catalog.profile(name), "notes": self.context.notes(name)})

    def search_catalog(self, query: str, limit: int = SEARCH_RESULTS) -> ToolResult:
        hits = self.search_index.search(query, max(1, min(int(limit), 50)))
        if not hits:
            return ToolResult({"query": query, "hits": [], "note": "nothing matched; try other words (English or Spanish) or list_tables"})
        return ToolResult({"query": query, "hits": hits})

    def run_sql(self, sql: str) -> ToolResult:
        frame = self.catalog.query(sql, MAX_ROWS_FOR_UI)
        head = frame.head(MAX_ROWS_FOR_AGENT)
        data = dict(
            columns=list(frame.columns), row_count=len(frame), truncated=len(frame) > MAX_ROWS_FOR_AGENT,
            rows=head.astype(object).where(head.notna(), None).to_dict("records"),
        )  # fmt: skip
        return ToolResult(data, table=frame)

    def render_dashboard(self, title: str, rows: list, subtitle: str = "", queries: list | None = None, question: str = "") -> ToolResult:
        """The question heads the dashboard: the one given, else the question the user is asking now."""
        spec = dict(title=title, subtitle=subtitle, rows=rows, queries=queries or [], question=question or self.current_question)
        compiled = compile_dashboard(spec, self.catalog.query, self.geometry, self.zones, self.catalog.materialize)
        rendered = sum(
            1 for message in compiled.messages[1]["updateComponents"]["components"] if message["component"] not in ("Row", "Column")
        )
        data = dict(
            rendered_components=rendered, errors=compiled.errors, **compiled.preview,
            note=_render_note(compiled.errors, compiled.preview.get("warnings", [])),
        )  # fmt: skip
        return ToolResult(data, dashboard=compiled.messages, errors=compiled.errors)

    def read_method(self, name: str) -> ToolResult:
        return ToolResult(self.methods.get(name).details())

    def run_method(self, name: str, inputs: dict, parameters: dict | None = None, save_as: str = "") -> ToolResult:
        """Runs a python method on tables given as read-only SQL; the result is kept as a table for dashboards."""
        method = self.methods.get(name)
        values, defaulted = self.methods.resolve_parameters(method, parameters or {})
        frames = {role: self.catalog.query(sql, MAX_METHOD_INPUT_ROWS + 1) for role, sql in inputs.items()}
        too_big = [role for role, frame in frames.items() if len(frame) > MAX_METHOD_INPUT_ROWS]
        if too_big:
            return ToolResult({"error": f"inputs {too_big} exceed {MAX_METHOD_INPUT_ROWS:,} rows; filter or aggregate them first"})
        result, isolation = self.methods.run(method, frames, values, self.catalog.data_dir)
        table = SAFE_NAME.sub("_", (save_as or name).lower()).strip("_")
        self.catalog.register_frame(table, result)
        head = result.head(METHOD_PREVIEW_ROWS)
        head = head.astype(object).where(head.notna(), None).to_dict("records")
        data = dict(
            table=table, rows=len(result), columns=list(result.columns), head=head,
            parameters=values, defaulted=defaulted, assumptions=assumptions_text(method, values, defaulted), isolation=isolation,
            check=method.header.get("check", ""), show_as=method.header.get("show_as", ""),
            note=f"Dashboards read it with SQL, e.g. select * from {table}. Put the assumptions line on the dashboard.",
        )  # fmt: skip
        return ToolResult(data, table=result)

    def list_stories(self) -> ToolResult:
        stories = [dict(id=story.id, name=story.name, question=story.question, versions=len(story.versions),
                        last_refresh=(story.last_refresh or {}).get("at")) for story in self.stories.list()]  # fmt: skip
        return ToolResult({"stories": stories})

    def refresh_story(self, story_id: str) -> ToolResult:
        """Reopens a saved story on today's data: same recipe, new numbers; reports which KPIs changed."""
        refreshed = self.stories.refresh(story_id, self)
        data = dict(story=story_id, version=refreshed.story.latest["version"], errors=refreshed.errors, changes=refreshed.changes,
                    note="The dashboard is on screen; summarise what changed since the last refresh.")  # fmt: skip
        return ToolResult(data, dashboard=refreshed.messages, errors=refreshed.errors)

    def radius_zone(self, lat: float, lon: float, radius_m: float, name: str = "", label: str = "") -> ToolResult:
        if not 0 < radius_m <= MAX_RADIUS_M:
            return ToolResult({"error": f"radius_m must be between 0 and {MAX_RADIUS_M}"})
        label = label or f"{radius_m:g} m around {lat:.4f}, {lon:.4f}"
        zone = Zone(self._name(name, "radius"), label, circle(lat, lon, radius_m), (lat, lon), "straight-line radius",
                    dict(radius_m=radius_m), radius_m=radius_m)  # fmt: skip
        return ToolResult(self.zones.add_zone(zone).summary())

    def geocode(self, query: str, near_lat: float | None = None, near_lon: float | None = None) -> ToolResult:
        near = (near_lat, near_lon) if near_lat is not None and near_lon is not None else None
        places = self.maps.geocode(query, near)
        if not places:
            return ToolResult({"error": f"no match for '{query}'; try the place's name in the data with run_sql, or add the city"})
        return ToolResult({"query": query, "provider": self.maps.name, "candidates": [vars(place) for place in places]})

    def isochrone(
        self, lat: float, lon: float, minutes: float | None = None, meters: float | None = None, mode: str = "car",
        name: str = "", label: str = "",
    ) -> ToolResult:  # fmt: skip
        if bool(minutes) == bool(meters):
            return ToolResult({"error": "give exactly one of minutes (travel time) or meters (travel distance)"})
        reach = self.maps.isochrone(lat, lon, minutes, meters, mode)
        budget = f"{minutes:g} min" if minutes else f"{meters / 1000:g} km"
        label = label or f"{budget} by {mode} from {lat:.4f}, {lon:.4f}"
        details = dict(mode=mode, minutes=minutes, meters=meters)
        zone = Zone(self._name(name, "reach"), label, reach.geometry, (lat, lon), f"{self.maps.name} isochrone", details)
        return ToolResult(self.zones.add_zone(zone).summary())

    def directions(self, stops: list[dict], mode: str = "car", name: str = "", label: str = "") -> ToolResult:
        points = [(float(stop["lat"]), float(stop["lon"])) for stop in stops]
        if len(points) < 2:
            return ToolResult({"error": "directions needs at least an origin and a destination"})
        route = self.maps.directions(points, mode)
        label = label or f"{mode} route, {len(points)} stops"
        stored = Route(self._name(name, "route"), label, route.coordinates, route.distance_m, route.duration_s, points, route.legs)
        return ToolResult(self.zones.add_route(stored).summary())

    def travel_times(self, origins: list[dict], destinations: list[dict], mode: str = "car", name: str = "") -> ToolResult:
        """Drive (or walk, cycle) time and road distance for every origin × destination, stored as a SQL table."""
        if not origins or not destinations or len(origins) * len(destinations) > MAX_MATRIX_ELEMENTS:
            return ToolResult({"error": f"give 1+ origins and 1+ destinations, at most {MAX_MATRIX_ELEMENTS} pairs in total"})
        matrix = self.maps.travel_times(_points(origins), _points(destinations), mode)
        frame = _travel_frame(origins, destinations, matrix)
        table = TRAVEL_TABLE_PREFIX + (SAFE_NAME.sub("_", name.lower()).strip("_") or str(len(self.travel_tables) + 1))
        self.catalog.register_frame(table, frame)
        self.travel_tables.append(table)
        reachable = frame.dropna(subset=["duration_min"])
        data = dict(
            table=table, provider=self.maps.name, mode=mode, pairs=len(frame), unreachable=len(frame) - len(reachable),
            columns=list(frame.columns), nearest=reachable.nsmallest(5, "duration_min").to_dict("records"),
            use_in_sql=f"select * from {table} order by duration_min", note="durations include typical traffic for driving now",
        )  # fmt: skip
        return ToolResult(data, table=frame)

    def _name(self, wanted: str, prefix: str) -> str:
        name = SAFE_NAME.sub("_", wanted.lower()).strip("_")
        return name or f"{prefix}_{len(self.zones.names()) + 1}"


def _render_note(errors: list[str], warnings: list[str]) -> str:
    if errors:
        return "Fix every error with another render_dashboard call."
    if warnings:
        return "Dashboard is on screen, but address every warning with another render_dashboard call."
    return "Dashboard is on screen."


def _points(stops: list[dict]) -> list[tuple[float, float]]:
    return [(float(stop["lat"]), float(stop["lon"])) for stop in stops]


def _travel_frame(origins: list[dict], destinations: list[dict], matrix: list[list]) -> pd.DataFrame:
    rows = []
    for origin_index, (origin, trips) in enumerate(zip(origins, matrix)):
        for destination_index, (destination, trip) in enumerate(zip(destinations, trips)):
            rows.append(dict(
                origin=origin.get("label", f"origin {origin_index + 1}"),
                destination=destination.get("label", f"destination {destination_index + 1}"),
                origin_lat=origin["lat"], origin_lon=origin["lon"], lat=destination["lat"], lon=destination["lon"],
                duration_min=None if trip.duration_s is None else round(trip.duration_s / 60, 1),
                distance_km=None if trip.distance_m is None else round(trip.distance_m / 1000, 2),
            ))  # fmt: skip
    return pd.DataFrame(rows)


TOOL_SPECS = [
    dict(
        name="list_tables",
        description="List the tables in the data layer with row counts, descriptions and column names.",
        input_schema={"type": "object", "properties": {}, "required": []},
    ),
    dict(
        name="search_catalog",
        description=(
            "Search the data catalog by meaning: table and column names, their descriptions, hints, the team's notes and each "
            "column's most common values (so 'Starbucks' finds the brand column). Returns the best tables and columns with what "
            "matched. Use it to find where something lives before describe_table."
        ),
        input_schema={"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]},
    ),
    dict(
        name="describe_table",
        description=(
            "Profile one table: each column's type, meaning, null share, distinct count, range or top values, sample rows, "
            "and the team's notes on it."
        ),
        input_schema={"type": "object", "properties": {"table": {"type": "string"}}, "required": ["table"]},
    ),
    dict(
        name="run_sql",
        description="Run one read-only DuckDB SQL query (SELECT/WITH) over the registered tables. Returns up to 100 rows to you.",
        input_schema={"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]},
    ),
    dict(
        name="render_dashboard",
        description=(
            "Generate a dashboard on the user's screen, streamed as A2UI messages. Give a title (the answer), an optional subtitle and "
            "rows of 1–4 components. kpi/chart/table/map components each carry their own read-only SQL; a kpi query returns one row "
            "(column 'value' or the first column). Maps come in three kinds: points (lat/lon rows), areas (rows keyed by a named area, "
            "drawn as outlines with hover popups) and hex (lat/lon rows binned into H3 cells); any map can add overlay_sql points "
            "and layers (names of zones and routes made with radius_zone, isochrone or directions). "
            "A chart over named areas can set map_view to add a Map tab. Work that several components share (a catchment, a score) goes "
            "in queries: each runs once and components select from it by id, e.g. 'select count(*) from scored'. "
            "Text and insight components bind numbers with ${/kpi/<id>} or "
            "${/data/<id>/<row>/<column>} (optional |percent, |compact, |currency, |integer). Returns KPI values, dataset heads, "
            "the resolved text, per-component query times (query_ms) and any errors."
        ),
        input_schema=DASHBOARD_SCHEMA,
    ),
    dict(
        name="read_method",
        description=(
            "Read one method file from the methods list in the prompt: its maths, parameters (defaults, ranges, guidance), inputs, "
            "how to check it and how to show it. Read it before using a method."
        ),
        input_schema={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    ),
    dict(
        name="run_method",
        description=(
            "Run a python method. inputs maps each input table the method needs to a read-only SQL query (≤ 50,000 rows); "
            "parameters override defaults within their ranges. The result is stored as a table (save_as, default the method name) "
            "for dashboards to query. Returns the head, the parameters used and an assumptions line to show on the dashboard."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "inputs": {"type": "object", "description": 'input name → SQL, e.g. {"candidates": "select lat, lon, colonia from ..."}'},
                "parameters": {"type": "object"},
                "save_as": {"type": "string", "description": "snake_case table name for the result"},
            },
            "required": ["name", "inputs"],
        },
    ),
    dict(
        name="list_stories",
        description="List the saved stories (dashboards a person saved by name), with when each was last refreshed.",
        input_schema={"type": "object", "properties": {}, "required": []},
    ),
    dict(
        name="refresh_story",
        description=(
            "Reopen a saved story on today's data and show it: its setup steps and queries re-run, every bound number and sentence "
            "updates, nothing is rewritten. Returns which KPIs changed since the last refresh. Use when asked to open, update or "
            "re-run a saved dashboard."
        ),
        input_schema={"type": "object", "properties": {"story_id": {"type": "string"}}, "required": ["story_id"]},
    ),
    dict(
        name="radius_zone",
        description=(
            "Make a named circular zone (straight-line distance) around a point. Then filter any table with "
            "in_zone('<name>', lat, lon) in SQL and draw it on maps via layers. Use for 'within 500 m of X'; for travel "
            "time use isochrone."
        ),
        input_schema={
            "type": "object",
            "properties": {**LOCATION, "radius_m": {"type": "number"}, **NAMING},
            "required": ["lat", "lon", "radius_m"],
        },
    ),
    dict(
        name="geocode",
        description=(
            "Find coordinates for a place name or address with the live maps API. Returns up to 5 candidates; pick the one "
            "that matches and say which you used. Look the place up in the data first (e.g. businesses.center_name for malls)."
        ),
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}, "near_lat": {"type": "number"}, "near_lon": {"type": "number"}},
            "required": ["query"],
        },
    ),
    dict(
        name="isochrone",
        description=(
            "The area reachable from a point within a travel time (minutes) or travel distance (meters), from the live maps "
            "API with typical traffic. Stores it as a named zone: filter with in_zone('<name>', lat, lon) in SQL, draw it "
            "with layers on a map. Returns its area and bounding box."
        ),
        input_schema={
            "type": "object",
            "properties": {
                **LOCATION,
                "minutes": {"type": "number"},
                "meters": {"type": "number"},
                "mode": {"type": "string", "enum": TRAVEL_MODES, "description": "default car"},
                **NAMING,
            },
            "required": ["lat", "lon"],
        },
    ),
    dict(
        name="travel_times",
        description=(
            "Travel time (minutes, with current typical traffic when driving) and road distance from each origin to each destination, "
            "from the live maps API; at most 100 pairs. Use it to rank places by drive time ('nearest pharmacies by car'): shortlist "
            "~20–50 candidates by straight-line distance with run_sql first. Stored as a SQL table travel_<name> with columns origin, "
            "destination, origin_lat, origin_lon, lat, lon, duration_min, distance_km, which dashboards can query and map."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "origins": {"type": "array", "items": STOP, "minItems": 1},
                "destinations": {"type": "array", "items": STOP, "minItems": 1},
                "mode": {"type": "string", "enum": ["car", "walk", "bike"], "description": "default car"},
                "name": {"type": "string", "description": "snake_case; the table becomes travel_<name>"},
            },
            "required": ["origins", "destinations"],
        },
    ),
    dict(
        name="directions",
        description=(
            "Driving route through 2+ stops (origin, optional waypoints, destination) from the live maps API: distance, "
            "travel time and per-leg figures. Stores the route by name to draw with layers on a map."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "stops": {"type": "array", "items": {"type": "object", "properties": LOCATION, "required": ["lat", "lon"]}, "minItems": 2},
                "mode": {"type": "string", "enum": ["car", "truck"], "description": "default car"},
                **NAMING,
            },
            "required": ["stops"],
        },
    ),
]
