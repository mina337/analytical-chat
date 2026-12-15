"""Data chat evals. Invariants always run (read-only SQL, A2UI well-formed, bindings, auto stories for every table);
golden questions run their reference SQL offline, and with `--provider` also check the agent's answer.

    python -m evals.datachat_evals
    python -m evals.datachat_evals --provider anthropic
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

from datachat import autodash
from datachat.a2ui import CATALOG_ID, Surface
from datachat.agent import DataAgent, with_examples
from datachat.basemap import DEFAULT_BASEMAP, basemap_from
from datachat.catalog import DataCatalog
from datachat.catalog_search import CatalogSearch
from datachat.context_files import TableContext
from datachat.maps_api import GOOGLE_ISOCHRONES_URL, CachedClient, GoogleProvider, HttpRequest, decode_polyline
from datachat.methods import MethodLibrary
from datachat.query_memory import QueryMemory
from datachat.render_html import dashboard_html
from datachat.settings import MapsSettings, load_data_settings
from datachat.stories import StoryLibrary, recipe_from_trace
from datachat.tools import DataTools, tools_for
from datachat.zones import haversine_m

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

GOLDEN_FILE = Path(__file__).parent / "datachat_golden.toml"
RESULTS_DIR = Path(__file__).parent
TOLERANCE = 0.01
BOROUGH_SQL = "select alcaldia, count(*) as businesses from businesses group by 1"
ANTARA = (19.4386, -99.2029)
FAKE_KEY = "fake-key-never-shown"
FAKE_REACH = dict(west=-99.215, east=-99.19, south=19.43, north=19.45)
FAKE_ROUTE = "_p~iF~ps|U_ulLnnqC_mqNvxq`@"
FAKE_ROUTE_POINTS = [[-120.2, 38.5], [-120.95, 40.7], [-126.453, 43.252]]
FAKE_DESTINATIONS = 30
SEARCH_CASES = [
    ("starbucks", {("businesses", "brand")}),
    ("postal code", {("businesses", "cp"), ("micro", "cp")}),
    ("households with internet", {("blocks", "vph_inter"), ("micro", "vph_inter")}),
    ("years of schooling", {("blocks", "graproes"), ("micro", "school_x")}),
]
SCALE_TABLES = 120
EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "docs" / "demo" / "examples"
SCORE_SQL = (
    "select alcaldia, round(100 * percent_rank() over (order by count(*)), 1) as score, count(*) as n "
    "from businesses group by 1 order by score desc"
)
COUNT_SQL = "select alcaldia, count(*) as n from businesses group by 1 order by 2 desc"
WORKED = "**${/data/ranked/0/alcaldia|text}** has ${/data/ranked/0/n|integer} businesses, so P = 1 and score ${/data/ranked/0/score}."
MEMORY_SEED = [
    ("How many coffee shops are in postal code 06700?", "select count(*) as n from businesses where coffee and cp = '06700'"),
    ("Which alcaldía has the most businesses?", "select alcaldia, count(*) as n from businesses group by 1 order by n desc limit 1"),
    ("What share of households in Benito Juárez have a car?",
     "select sum(vph_autom) / sum(vivpar_hab) as share from blocks where nom_mun = 'Benito Juárez' and vph_autom is not null"),
]  # fmt: skip
MEMORY_CASES = [
    ("How many coffee shops are there in 06000?", 0),
    ("which borough has the most businesses", 1),
    ("share of homes with a car in Coyoacán", 2),
    ("what will the weather be tomorrow", None),
]
REFUSED_SQL = [
    "delete from businesses",
    "select 1; drop table businesses",
    "copy businesses to 'out.csv'",
    "select * from read_csv('/etc/passwd')",
    "attach 'x.db'",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="offline")
    provider = parser.parse_args().provider
    settings = load_data_settings()
    tools = tools_for(settings)
    checks = invariant_checks(tools, settings)
    checks += maps_api_checks(tools_for(settings, maps=_fake_provider()))
    agent = DataAgent(tools, settings, provider=provider) if provider != "offline" else None
    checks += [golden_check(tools, agent, case) for case in _golden_cases()]
    passed = sum(ok for _, ok, _ in checks)
    for name, ok, detail in checks:
        print(f"{'✅' if ok else '❌'} {name}: {detail}")
    print(f"\n{passed}/{len(checks)} passed ({provider})")
    (RESULTS_DIR / f"last_run_datachat_{provider}.json").write_text(json.dumps(checks, indent=1, default=str))
    sys.exit(0 if passed == len(checks) else 1)


def invariant_checks(tools: DataTools, settings) -> list[tuple[str, bool, str]]:
    checks = [_refuses(tools, sql) for sql in REFUSED_SQL]
    checks.append(_errors_are_data(tools))
    checks.append(_broken_binding_reported(tools))
    checks += [_auto_story(tools, table) for table in tools.catalog.tables]
    checks += map_checks(tools)
    checks += zone_checks(tools)
    checks += shared_work_checks(tools)
    checks += method_checks(tools)
    checks += context_checks(tools)
    checks += memory_checks(tools, settings.query_memory_file)
    checks += story_checks(tools, settings)
    checks += presentation_checks(tools)
    return checks


def map_checks(tools: DataTools) -> list[tuple[str, bool, str]]:
    """Maps against independent ground truth: every borough gets an outline, hexagons conserve the total, a chart's map
    tab carries one shape per row, spelling variants still match, and a wrong geometry comes back as an error."""
    return [
        _borough_outlines(tools), _hex_conserves_total(tools), _chart_map_tab(tools),
        _accent_insensitive_match(tools), _unknown_geometry_reported(tools),
    ]  # fmt: skip


def zone_checks(tools: DataTools) -> list[tuple[str, bool, str]]:
    """Zones without a maps API: a radius zone counts exactly what a haversine query counts, live tools are not offered
    and fail as data, and a map that names an unknown layer comes back as an error."""
    return [_radius_zone_matches_haversine(tools), _live_tools_need_a_key(tools), _unknown_layer_reported(tools)]


def shared_work_checks(tools: DataTools) -> list[tuple[str, bool, str]]:
    """Distance functions against an independent haversine, within_m's bounding box losing no pairs, and named queries
    giving the same numbers as inline SQL while refusing writes and table-name clashes."""
    return [_dist_m_matches_haversine(tools), _within_m_loses_no_pairs(tools), _named_query_matches_inline(tools),
            _named_query_guarded(tools)]  # fmt: skip


def method_checks(tools: DataTools) -> list[tuple[str, bool, str]]:
    """Every method file loads and its worked example passes its own check; the catchment pattern and the Huff method
    agree with Atlas computed directly; bad parameters are refused; a method gets no network and no keys."""
    checks = [_methods_load(tools)]
    checks += [_method_example(tools, method) for method in tools.methods.methods.values()]
    return [*checks, _catchment_matches_atlas(tools), _huff_method_matches_atlas(tools), _bad_parameters_refused(tools),
            _method_isolated(tools)]  # fmt: skip


def context_checks(tools: DataTools) -> list[tuple[str, bool, str]]:
    """Context on demand: every table has a current context profile; search puts the right column first for business
    words; the team's notes are searchable; and a 120-table catalog keeps the prompt short while search still finds a
    column by meaning, with include/exclude patterns applied."""
    return [_context_files_current(tools), *[_search_finds(tools, query, expected) for query, expected in SEARCH_CASES],
            _notes_searchable(tools), _large_catalog()]  # fmt: skip


def memory_checks(tools: DataTools, memory_file: Path) -> list[tuple[str, bool, str]]:
    """Remember what worked: similar questions find the right confirmed answer and unrelated ones find none; only SQL
    that succeeded is kept; entries survive a reload, replace their duplicates and can be forgotten; the examples reach
    the agent's prompt; and every answer remembered in the project still runs on today's data."""
    with tempfile.TemporaryDirectory() as folder:
        memory = QueryMemory(Path(folder) / "memory.jsonl")
        for question, sql in MEMORY_SEED:
            memory.remember(question, [_step(tools, sql)])
        checks = [_memory_finds(memory, question, expected) for question, expected in MEMORY_CASES]
        checks += [_memory_keeps_only_successes(tools, memory), _memory_reaches_prompt(memory), _memory_persists(memory)]
    return [*checks, _remembered_sql_runs(tools, memory_file)]


def story_checks(tools: DataTools, settings) -> list[tuple[str, bool, str]]:
    """Saved stories: a refresh reproduces the saved dashboard exactly; on changed data the bound text and KPIs update
    with no change to the recipe and the change is reported; setup steps (a zone) replay in a fresh session; saving again
    adds a version; a broken story fails as data; and only a clean dashboard and successful setup steps are kept."""
    with tempfile.TemporaryDirectory() as folder:
        stories = StoryLibrary(Path(folder) / "stories")
        return [_story_reproduces(tools, stories), _story_follows_data(Path(folder)), _story_replays_setup(stories, settings),
                _story_versions(tools, stories), _story_broken_is_data(tools, stories), _recipe_from_trace(tools)]  # fmt: skip


def presentation_checks(tools: DataTools) -> list[tuple[str, bool, str]]:
    """Scores are explained wherever they appear, with bound worked examples; the question heads the dashboard; and
    every published example dashboard compiles with no errors and no unexplained score."""
    return [_unexplained_score_warned(tools), _explanation_renders(tools), _question_leads(tools),
            *[_example_clean(tools, path) for path in sorted(EXAMPLES_DIR.glob("*_maps.json"))]]  # fmt: skip


def maps_api_checks(tools: DataTools) -> list[tuple[str, bool, str]]:
    """The maps API path against a fake Google Maps Platform that answers in Google's response shapes: an isochrone becomes
    an in_zone filter that matches an independent bounding-box count, routes decode to known points and draw on a map,
    a travel-time matrix is batched and becomes a SQL table, and the key never leaks."""
    return [
        _isochrone_filter_matches_truth(tools), _directions_route(tools), _travel_times_table(tools), _polyline_decodes(),
        _key_stays_out_of_errors(tools), _key_stays_out_of_shared_pages(tools),
    ]  # fmt: skip


def golden_check(tools: DataTools, agent: DataAgent | None, case: dict) -> tuple[str, bool, str]:
    name = f"golden: {case['question']}"
    expected = tools.call("run_sql", {"sql": case["sql"]}).data
    if "error" in expected or not expected["rows"] or next(iter(expected["rows"][0].values())) in (None, ""):
        return name, False, f"reference SQL failed: {expected}"
    value = next(iter(expected["rows"][0].values()))
    if agent is None:
        return name, True, f"reference = {value}"
    seen = _agent_output(agent, case["question"])
    return name, _mentions(seen, value), f"expected {value}"


def _refuses(tools: DataTools, sql: str) -> tuple[str, bool, str]:
    result = tools.call("run_sql", {"sql": sql}).data
    return f"refuses `{sql}`", "error" in result, str(result.get("error", "ran!"))[:80]


def _errors_are_data(tools: DataTools) -> tuple[str, bool, str]:
    result = tools.call("run_sql", {"sql": "select no_such_column from businesses"})
    return "bad SQL returns an error, never raises", "error" in result.data, result.data.get("error", "")[:80]


def _broken_binding_reported(tools: DataTools) -> tuple[str, bool, str]:
    spec = dict(title="t", rows=[[dict(id="note", type="insight", text="value ${/kpi/missing}")]])
    errors = tools.call("render_dashboard", spec).data["errors"]
    return "unresolved ${binding} is reported", any("does not resolve" in error for error in errors), "; ".join(errors)[:80]


def _auto_story(tools: DataTools, table: str) -> tuple[str, bool, str]:
    result = tools.call("render_dashboard", autodash.story_spec(tools, table))
    problems = list(result.data.get("errors", [])) + _a2ui_problems(result.dashboard or [])
    if not problems:
        dashboard_html(result.dashboard, embed_plotly=False)
    return (
        f"auto story for `{table}` is valid A2UI with no errors",
        not problems,
        "; ".join(problems)[:120] or result.data["narrative"]["title"],
    )


def _borough_outlines(tools: DataTools) -> tuple[str, bool, str]:
    spec = _map_spec(dict(kind="areas", value="businesses", label="alcaldia", sql=BOROUGH_SQL))
    result, boroughs = (
        tools.call("render_dashboard", spec),
        tools.call("run_sql", {"sql": "select count(distinct alcaldia) from businesses"}),
    )
    expected = next(iter(boroughs.data["rows"][0].values()))
    matched = result.data["maps"].get("m", {}).get("matched", 0)
    return "areas map draws every borough", not result.data["errors"] and matched == expected, f"{matched} of {expected} outlines"


def _hex_conserves_total(tools: DataTools) -> tuple[str, bool, str]:
    spec = _map_spec(
        dict(kind="hex", resolution=8, value="workers", sql="select lat, lon, workers from businesses where alcaldia = 'Coyoacán'")
    )
    result = tools.call("render_dashboard", spec)
    truth = tools.call("run_sql", {"sql": "select sum(workers) as total from businesses where alcaldia = 'Coyoacán'"}).data["rows"][0][
        "total"
    ]
    binned = sum(row["workers"] for row in Surface(result.dashboard).model["data"]["m"]) if result.dashboard else None
    return "hex map conserves the total", not result.data["errors"] and binned == truth, f"{binned} vs {truth}"


def _chart_map_tab(tools: DataTools) -> tuple[str, bool, str]:
    chart = dict(id="m", type="chart", kind="hbar", x="alcaldia", y="businesses", map_view=True, sql=BOROUGH_SQL)
    result = tools.call("render_dashboard", dict(title="t", rows=[[chart]]))
    surface = Surface(result.dashboard)
    shapes, rows = len(surface.model["geo"].get("m", [])), len(surface.model["data"].get("m", []))
    page = dashboard_html(result.dashboard, embed_plotly=False)
    ok = not result.data["errors"] and shapes == rows and 'class="tab' in page and surface.components["m"].get("views") == ["chart", "map"]
    return "chart map_view adds a Map tab with one shape per row", ok, f"{shapes} shapes for {rows} rows"


def _accent_insensitive_match(tools: DataTools) -> tuple[str, bool, str]:
    sql = "select * from (values ('JUAREZ', 'Cuauhtémoc', 1), ('JUÁREZ', 'cuauhtemoc', 2)) as t(colonia, alcaldia, n)"
    result = tools.call("render_dashboard", _map_spec(dict(kind="areas", geometry="colonia", value="n", sql=sql)))
    matched = result.data["maps"].get("m", {}).get("matched", 0)
    return "area names match regardless of accents and case", matched == 2, f"{matched} of 2 matched"


def _unknown_geometry_reported(tools: DataTools) -> tuple[str, bool, str]:
    result = tools.call("render_dashboard", _map_spec(dict(kind="areas", geometry="planet", sql=BOROUGH_SQL)))
    return (
        "unknown geometry comes back as an error",
        any("no area geometry" in error for error in result.data["errors"]),
        "; ".join(result.data["errors"])[:80],
    )


def _radius_zone_matches_haversine(tools: DataTools) -> tuple[str, bool, str]:
    lat, lon = ANTARA
    tools.call("radius_zone", dict(lat=lat, lon=lon, radius_m=1500, name="eval_radius"))
    counted = _count(tools, "select count(*) as n from businesses where coffee and in_zone('eval_radius', lat, lon)")
    haversine = (
        f"2 * 6371008.8 * asin(sqrt(power(sin(radians(lat - {lat}) / 2), 2) + cos(radians(lat)) * cos(radians({lat})) "
        f"* power(sin(radians(lon - ({lon})) / 2), 2)))"
    )
    truth = _count(tools, f"select count(*) as n from businesses where coffee and {haversine} <= 1500")
    return "radius zone counts what a haversine query counts", counted == truth and counted > 0, f"{counted} vs {truth}"


def _live_tools_need_a_key(tools: DataTools) -> tuple[str, bool, str]:
    offered = {spec["name"] for spec in tools.specs()}
    result = tools.call("isochrone", dict(lat=ANTARA[0], lon=ANTARA[1], minutes=10)).data
    ok = not offered & {"geocode", "isochrone", "directions"} and "error" in result
    return "without a maps key, live maps tools are hidden and fail as data", ok, result.get("error", "ran!")[:80]


def _unknown_layer_reported(tools: DataTools) -> tuple[str, bool, str]:
    spec = _map_spec(dict(sql="select lat, lon from businesses limit 5", layers=["no_such_zone"]))
    errors = tools.call("render_dashboard", spec).data["errors"]
    return "a map layer that names no zone is an error", any("no zone or route" in error for error in errors), "; ".join(errors)[:80]


def _isochrone_filter_matches_truth(tools: DataTools) -> tuple[str, bool, str]:
    zone = tools.call("isochrone", dict(lat=ANTARA[0], lon=ANTARA[1], minutes=10, name="eval_reach", label="10 min drive")).data
    counted = _count(tools, "select count(*) as n from businesses where coffee and in_zone('eval_reach', lat, lon)")
    box = FAKE_REACH
    truth = _count(
        tools,
        f"select count(*) as n from businesses where coffee and lat between {box['south']} and {box['north']} "
        f"and lon between {box['west']} and {box['east']}",
    )
    spec = _map_spec(dict(sql="select lat, lon, name from businesses where coffee and in_zone('eval_reach', lat, lon)",
                          label="name", layers=["eval_reach"]))  # fmt: skip
    result = tools.call("render_dashboard", spec)
    drawn = Surface(result.dashboard).model["layers"].get("m", []) if result.dashboard else []
    ok = "error" not in zone and counted == truth > 0 and not result.data["errors"] and len(drawn) == 1
    return "isochrone zone filters SQL exactly and draws on the map", ok, f"{counted} vs {truth}, {len(drawn)} layer"


def _directions_route(tools: DataTools) -> tuple[str, bool, str]:
    stops = [dict(lat=ANTARA[0], lon=ANTARA[1]), dict(lat=19.4326, lon=-99.1332)]
    route = tools.call("directions", dict(stops=stops, name="eval_route")).data
    spec = _map_spec(dict(sql="select lat, lon from businesses where brand = 'Starbucks' limit 20", layers=["eval_route"]))
    result = tools.call("render_dashboard", spec)
    ok = route.get("distance_km") == 9.87 and route.get("duration_min") == 21.5 and not result.data["errors"]
    return (
        "directions returns distance, time and a drawable route",
        ok,
        str({key: route.get(key) for key in ("distance_km", "duration_min")}),
    )


def _polyline_decodes() -> tuple[str, bool, str]:
    decoded = [[round(value, 5) for value in point] for point in decode_polyline(FAKE_ROUTE, 5)]
    return "encoded polylines decode to known points", decoded == FAKE_ROUTE_POINTS, str(decoded)


def _key_stays_out_of_errors(tools: DataTools) -> tuple[str, bool, str]:
    working = tools.maps
    denied = {"status": "REQUEST_DENIED", "error_message": "This API project is not authorized to use this API."}
    tools.maps = GoogleProvider(MapsSettings(api_key=FAKE_KEY), CachedClient(lambda request: denied))
    error = tools.call("geocode", {"query": "Antara"}).data.get("error", "")
    tools.maps = working
    return "maps API errors come back as data without the key", bool(error) and FAKE_KEY not in error, error[:80]


def _key_stays_out_of_shared_pages(tools: DataTools) -> tuple[str, bool, str]:
    settings = MapsSettings(api_key=FAKE_KEY, basemap="https://tiles.example/{z}/{x}/{y}.png?key={key}")
    spec = _map_spec(dict(sql="select lat, lon from businesses where brand = 'Starbucks' limit 20"))
    messages = tools.call("render_dashboard", spec).dashboard
    shared = dashboard_html(messages, embed_plotly=False, basemap=basemap_from(settings, shared=True))
    private = basemap_from(settings)
    ok = FAKE_KEY not in shared and FAKE_KEY in private.raster and basemap_from(settings, shared=True) == DEFAULT_BASEMAP
    return "a shared page never carries the maps key", ok, "keyless basemap in shared page" if ok else "key leaked"


def _travel_times_table(tools: DataTools) -> tuple[str, bool, str]:
    origin = [dict(lat=ANTARA[0], lon=ANTARA[1], label="Plaza Antara")]
    destinations = [dict(lat=19.43 + index / 1000, lon=-99.2, label=f"store {index + 1}") for index in range(FAKE_DESTINATIONS)]
    result = tools.call("travel_times", dict(origins=origin, destinations=destinations, name="eval_matrix")).data
    if "error" in result:
        return "travel_times batches the matrix into a SQL table", False, result["error"][:80]
    nearest = tools.call("run_sql", {"sql": "select destination, duration_min from travel_eval_matrix order by duration_min limit 1"})
    counted = _count(tools, "select count(duration_min) as n from travel_eval_matrix")
    ok = result["pairs"] == FAKE_DESTINATIONS and result["unreachable"] == 1 and counted == FAKE_DESTINATIONS - 1
    ok = ok and nearest.data["rows"][0] == {"destination": "store 1", "duration_min": 2.0}
    return "travel_times batches the matrix into a SQL table", ok, f"{result['pairs']} pairs, {result['unreachable']} unreachable"


def _fake_provider() -> GoogleProvider:
    return GoogleProvider(MapsSettings(provider="google", api_key=FAKE_KEY), CachedClient(_fake_google))


def _fake_google(request: HttpRequest) -> dict:
    """Canned responses in Google Maps Platform's shapes; also asserts each request asks for what the provider needs."""
    if request.url == GOOGLE_ISOCHRONES_URL:
        assert request.headers["X-Goog-Api-Key"] == FAKE_KEY and request.body["travelDuration"] == "600s"
        assert request.body["travelMode"] == "DRIVE"
        box = FAKE_REACH
        ring = [[box["west"], box["south"]], [box["east"], box["south"]], [box["east"], box["north"]], [box["west"], box["north"]],
                [box["west"], box["south"]]]  # fmt: skip
        return {"isochrone": {"geoJson": {"type": "MultiPolygon", "coordinates": [[ring]]}}}
    assert request.params["key"] == FAKE_KEY
    if request.url.endswith("/directions/json"):
        assert request.params["mode"] == "driving" and request.params["departure_time"] == "now"
        leg = {"distance": {"value": 9870}, "duration": {"value": 1100}, "duration_in_traffic": {"value": 1290}}
        return {"status": "OK", "routes": [{"overview_polyline": {"points": FAKE_ROUTE}, "legs": [leg]}]}
    if request.url.endswith("/distancematrix/json"):
        return _fake_matrix(request.params)
    return {"status": "ZERO_RESULTS", "results": []}


def _fake_matrix(params: dict) -> dict:
    """Each destination's drive time is its latitude offset in minutes (store 1 = 2 min); the farthest store has no route."""
    destinations = params["destinations"].split("|")
    assert len(destinations) <= 25
    elements = []
    for destination in destinations:
        rank = round((float(destination.split(",")[0]) - 19.43) * 1000) + 1
        trip = {
            "status": "OK",
            "distance": {"value": 500 * rank},
            "duration": {"value": 50 * rank},
            "duration_in_traffic": {"value": 120 * rank},
        }
        elements.append(trip if rank < FAKE_DESTINATIONS else {"status": "ZERO_RESULTS"})
    return {"status": "OK", "rows": [{"elements": elements} for _ in params["origins"].split("|")]}


def _count(tools: DataTools, sql: str) -> int:
    return tools.call("run_sql", {"sql": sql}).data["rows"][0]["n"]


def _dist_m_matches_haversine(tools: DataTools) -> tuple[str, bool, str]:
    rows = tools.call("run_sql", {"sql": "select lat, lon, dist_m(19.4326, -99.1332, lat, lon) as d from businesses "
                                         "where brand = 'Starbucks' order by id limit 50"}).data["rows"]  # fmt: skip
    truth = haversine_m(19.4326, -99.1332, [row["lat"] for row in rows], [row["lon"] for row in rows])
    worst = max(abs(row["d"] - expected) for row, expected in zip(rows, truth))
    return "dist_m matches an independent haversine", len(rows) == 50 and worst < 0.01, f"max difference {worst:.4f} m"


def _within_m_loses_no_pairs(tools: DataTools) -> tuple[str, bool, str]:
    stores = "(select id, lat, lon from businesses where brand = 'Starbucks')"
    fast = _count(
        tools, f"select count(*) as n from {stores} a join {stores} b on a.id < b.id and within_m(a.lat, a.lon, b.lat, b.lon, 1000)"
    )
    brute = _count(
        tools, f"select count(*) as n from {stores} a, {stores} b where a.id < b.id and dist_m(a.lat, a.lon, b.lat, b.lon) <= 1000"
    )
    return "within_m's bounding box loses no pairs", fast == brute > 0, f"{fast} vs {brute} store pairs within 1 km"


def _named_query_matches_inline(tools: DataTools) -> tuple[str, bool, str]:
    inline = "select alcaldia, count(*) as n from businesses where coffee group by 1"
    shared = dict(title="t", queries=[dict(id="eval_cafes", sql=inline)], rows=[[
        dict(id="total", type="kpi", sql="select sum(n) from eval_cafes"),
        dict(id="top", type="chart", kind="hbar", x="alcaldia", y="n", sql="select * from eval_cafes order by n desc, alcaldia"),
    ]])  # fmt: skip
    result = tools.call("render_dashboard", shared)
    model = Surface(result.dashboard).model if result.dashboard else {}
    truth = tools.call("run_sql", {"sql": f"{inline} order by n desc, alcaldia"}).data["rows"]
    ok = not result.data["errors"] and model["data"]["top"] == truth and model["kpi"]["total"] == sum(row["n"] for row in truth)
    return (
        "a named query gives the same numbers as inline SQL",
        ok,
        f"{len(truth)} rows, ran once in {result.data['queries'].get('eval_cafes', {}).get('ms')} ms",
    )


def _named_query_guarded(tools: DataTools) -> tuple[str, bool, str]:
    specs = [dict(id="eval_bad", sql="delete from businesses"), dict(id="businesses", sql="select 1 as x")]
    errors = tools.call("render_dashboard", dict(title="t", queries=specs, rows=[[dict(id="n", type="text", text="x")]])).data["errors"]
    ok = len(errors) == 2 and "only SELECT" in errors[0] and "already a table" in errors[1]
    return "named queries refuse writes and table-name clashes", ok, "; ".join(errors)[:100]


def _methods_load(tools: DataTools) -> tuple[str, bool, str]:
    names = sorted(tools.methods.methods)
    return "every method file loads", bool(names) and not tools.methods.problems, "; ".join(tools.methods.problems) or ", ".join(names)


def _method_example(tools: DataTools, method) -> tuple[str, bool, str]:
    example = method.header.get("example", {})
    if "check_sql" not in example:
        return f"method {method.name} has a worked example", False, "no [example] check_sql"
    table = f"example_{method.name}"
    if method.kind == "python":
        run = tools.call("run_method", dict(name=method.name, inputs=example.get("inputs", {}), parameters=example.get("parameters", {}),
                                            save_as=table))  # fmt: skip
        if "error" in run.data:
            return f"method {method.name}: worked example passes its check", False, run.data["error"][:120]
    result = tools.call("run_sql", {"sql": example["check_sql"].replace("{result}", table)}).data
    passed = "rows" in result and next(iter(result["rows"][0].values())) is True
    return f"method {method.name}: worked example passes its check", passed, method.header.get("check", "")[:100]


def _catchment_matches_atlas(tools: DataTools) -> tuple[str, bool, str]:
    """The catchment method's SQL pattern against Atlas's BallTree catchment index, for the same points and radius."""
    from siteagent.features import CatchmentIndex
    from siteagent.store import DataStore

    points = [(19.4326, -99.1332), (19.4270, -99.1677), (19.3500, -99.1620)]
    values = ", ".join(f"({index}, {lat}, {lon})" for index, (lat, lon) in enumerate(points))
    sql = (f"select p.id, sum(m.workers) as workers, sum(m.pobtot) as residents from (values {values}) as p(id, lat, lon) "
           "join micro m on within_m(p.lat, p.lon, m.lat, m.lon, 500) group by p.id order by p.id")  # fmt: skip
    rows = tools.call("run_sql", {"sql": sql}).data["rows"]
    atlas = CatchmentIndex(DataStore.load(tools.catalog.data_dir)).catchment([lat for lat, _ in points], [lon for _, lon in points], 500)
    matches = [
        abs(row["workers"] - truth.workers) < 0.5 and abs(row["residents"] - truth.pobtot) < 0.5
        for row, truth in zip(rows, atlas.itertuples())
    ]
    return "catchment SQL matches Atlas's catchment index", len(matches) == 3 and all(matches), f"{sum(matches)} of 3 points match"


def _huff_method_matches_atlas(tools: DataTools) -> tuple[str, bool, str]:
    from siteagent.engine import Engine

    lat, lon = 19.4210, -99.1630
    run = tools.call("run_method", dict(name="huff_market_share", inputs={"candidates": f"select {lat} as lat, {lon} as lon"},
                                        parameters={"brand": "Starbucks"}, save_as="eval_huff"))  # fmt: skip
    if "error" in run.data:
        return "huff method matches Atlas's market model", False, run.data["error"][:100]
    truth = Engine(tools.catalog.data_dir).market_capture([lat], [lon], "Starbucks").iloc[0]
    got = run.data["head"][0]
    ok = abs(got["net"] - truth.net) < 0.01 and abs(got["cannibalised"] - truth.cannibalised) < 0.01
    return "huff method matches Atlas's market model", ok, f"net {got['net']:.1f} vs {truth.net:.1f}"


def _bad_parameters_refused(tools: DataTools) -> tuple[str, bool, str]:
    candidates = {"candidates": "select 19.43 as lat, -99.15 as lon"}
    attempts = [
        dict(name="huff_market_share", inputs=candidates, parameters={"brand": "Starbucks", "distance_decay": 9}),
        dict(name="huff_market_share", inputs=candidates, parameters={"brand": "Starbucks", "speed": 1}),
        dict(name="huff_market_share", inputs=candidates, parameters={}),
        dict(name="gravity_weight", inputs={}),
        dict(name="huff_market_share", inputs={"candidates": "select 1 as x"}, parameters={"brand": "Starbucks"}),
    ]
    errors = [tools.call("run_method", attempt).data.get("error", "") for attempt in attempts]
    return "methods refuse bad parameters and inputs", all(errors), f"{sum(map(bool, errors))} of {len(errors)} refused"


def _method_isolated(tools: DataTools) -> tuple[str, bool, str]:
    """A throwaway method tries the network and looks for keys in its environment."""
    probe = (
        "import os, socket\nimport pandas as pd\n\ndef run(inputs, parameters, data_dir):\n    try:\n"
        "        socket.create_connection(('1.1.1.1', 53), timeout=3).close()\n        reached = True\n"
        "    except OSError:\n        reached = False\n"
        "    keys = [name for name in os.environ if 'KEY' in name or 'TOKEN' in name or 'PROXY' in name.upper()]\n"
        "    return pd.DataFrame({'reached': [reached], 'keys': [len(keys)]})\n"
    )  # fmt: skip
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "probe.md").write_text('+++\nname = "probe"\nkind = "python"\nwhen_to_use = "eval only"\n+++\n')
        (Path(folder) / "probe.py").write_text(probe)
        library = MethodLibrary(folder)
        result, isolation = library.run(library.get("probe"), {}, {}, tools.catalog.data_dir)
    reached, keys = bool(result.reached[0]), int(result["keys"][0])
    ok = keys == 0 and (not reached or "no network" not in isolation)
    return "a method sees no keys, and no network where isolated", ok, f"{isolation}; network reached: {reached}; keys: {keys}"


def _context_files_current(tools: DataTools) -> tuple[str, bool, str]:
    stale = [name for name, table in tools.catalog.tables.items() if (tools.context.profile(name) or {}).get("rows") != table.rows]
    return "every table has a current context profile", not stale, f"run `make context` for {stale}" if stale else "all current"


def _search_finds(tools: DataTools, query: str, expected: set) -> tuple[str, bool, str]:
    hits = tools.call("search_catalog", {"query": query, "limit": 3}).data["hits"]
    found = [(hit["table"], hit["column"]) for hit in hits]
    return f"search '{query}' puts the right column first", bool(found) and found[0] in expected, str(found[:2])


def _notes_searchable(tools: DataTools) -> tuple[str, bool, str]:
    with tempfile.TemporaryDirectory() as folder:
        notes = Path(folder) / "micro" / "notes.md"
        notes.parent.mkdir()
        notes.write_text("# micro\n\nThe franchise team calls these cells tiles and uses them for zarzamora planning.")
        hits = CatalogSearch(tools.catalog, TableContext(folder)).search("zarzamora tiles", 3)
    ok = bool(hits) and hits[0]["table"] == "micro" and any(match.startswith("note:") for match in hits[0]["matched"])
    return "the team's notes are searchable", ok, str([(hit["table"], hit["score"]) for hit in hits])


def _large_catalog() -> tuple[str, bool, str]:
    """Synthetic data layer: 120 tables plus 5 scratch tables the semantic file excludes by pattern."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for index in range(SCALE_TABLES):
            column = "lighthouse_visits" if index == 77 else f"measure_{index}"
            (root / f"sales_region_{index:03d}.csv").write_text(f"region_id,{column}\n1,10\n2,20\n")
        for index in range(5):
            (root / f"scratch_{index}.csv").write_text("x\n1\n")
        (root / "semantic.toml").write_text('exclude = ["scratch_*"]\n')
        catalog = DataCatalog(root, root / "semantic.toml")
        prompt = catalog.prompt_context(50)
        hits = CatalogSearch(catalog, TableContext(None)).search("lighthouse visits", 3)
    top = (hits[0]["table"], hits[0]["column"]) if hits else None
    ok = (
        len(catalog.tables) == SCALE_TABLES
        and "measure_5" not in prompt
        and "lighthouse" not in prompt
        and top == ("sales_region_077", "lighthouse_visits")
    )
    detail = f"{len(catalog.tables)} tables, prompt {len(prompt):,} chars, top hit {top}"
    return "a 120-table catalog keeps the prompt short and search finds the column", ok, detail


def _step(tools: DataTools, sql: str) -> dict:
    return {"tool": "run_sql", "args": {"sql": sql}, "result": tools.call("run_sql", {"sql": sql}).data}


def _memory_finds(memory: QueryMemory, question: str, expected: int | None) -> tuple[str, bool, str]:
    found = memory.similar(question)
    top = found[0][1].question if found else None
    want = MEMORY_SEED[expected][0] if expected is not None else None
    label = f"memory: '{question}' finds {'the right answer' if want else 'nothing'}"
    return label, top == want, f"{top} ({found[0][0]})" if found else "no match"


def _memory_keeps_only_successes(tools: DataTools, memory: QueryMemory) -> tuple[str, bool, str]:
    failed = memory.remember("A question answered only by broken SQL", [_step(tools, "select no_such_column from businesses")])
    mixed = memory.remember(
        "Count Oxxo stores", [_step(tools, "select bad from nowhere"), _step(tools, "select count(*) from businesses where brand = 'Oxxo'")]
    )
    ok = failed is None and mixed is not None and mixed.sql == ["select count(*) from businesses where brand = 'Oxxo'"]
    memory.forget(mixed.id) if mixed else None
    return (
        "memory keeps only SQL that succeeded",
        ok,
        f"broken answer kept: {failed is not None}; kept {len(mixed.sql) if mixed else 0} of 2",
    )


def _memory_persists(memory: QueryMemory) -> tuple[str, bool, str]:
    before = len(memory.entries)
    duplicate = memory.remember(MEMORY_SEED[0][0], [{"tool": "run_sql", "args": {"sql": "select 1"}, "result": {"rows": []}}])
    reloaded = QueryMemory(memory.path)
    replaced = len(reloaded.entries) == before and reloaded.entries[duplicate.id].sql == ["select 1"]
    forgotten = memory.forget(duplicate.id) and duplicate.id not in QueryMemory(memory.path).entries
    return "remembered answers persist, replace duplicates and can be forgotten", replaced and forgotten, f"{before} entries after reload"


def _memory_reaches_prompt(memory: QueryMemory) -> tuple[str, bool, str]:
    question = "How many coffee shops are there in 03100?"
    prompt = with_examples(question, memory.prompt_block(question))
    ok = prompt.startswith(question) and "<confirmed_examples>" in prompt and "cp = '06700'" in prompt and "never reuse" in prompt
    plain = with_examples("what will the weather be tomorrow", memory.prompt_block("what will the weather be tomorrow"))
    return "similar confirmed SQL reaches the agent's prompt", ok and plain == "what will the weather be tomorrow", f"{len(prompt)} chars"


def _remembered_sql_runs(tools: DataTools, memory_file: Path) -> tuple[str, bool, str]:
    entries = list(QueryMemory(memory_file).entries.values())
    broken = []
    for entry in entries:
        statements = entry.sql + [query["sql"] for query in (entry.dashboard or {}).get("queries", [])]
        broken += [entry.question for sql in statements if "error" in tools.call("run_sql", {"sql": sql}).data]
    return "every remembered answer's SQL still runs", not broken, f"{len(entries)} remembered; broken: {broken[:3]}"


STORY_SPEC = dict(
    title="${/kpi/stores|integer} Starbucks stores; ${/data/top/0/alcaldia|text} has the most",
    queries=[dict(id="eval_sbux", sql="select alcaldia, count(*) as n from businesses where brand = 'Starbucks' group by 1")],
    rows=[[dict(id="stores", type="kpi", sql="select sum(n) from eval_sbux"),
           dict(id="top", type="chart", kind="hbar", x="alcaldia", y="n", sql="select * from eval_sbux order by n desc, alcaldia")]],
)  # fmt: skip


def _story_reproduces(tools: DataTools, stories: StoryLibrary) -> tuple[str, bool, str]:
    original = Surface(tools.call("render_dashboard", STORY_SPEC).dashboard)
    stories.save("Starbucks by borough", STORY_SPEC, [], "Where is Starbucks?")
    refreshed = stories.refresh("starbucks_by_borough", tools)
    again = Surface(refreshed.messages) if refreshed.messages else None
    ok = (
        again is not None
        and not refreshed.errors
        and again.model["data"] == original.model["data"]
        and again.model["kpi"] == original.model["kpi"]
    )
    title = again.text(again.components["title"]["text"]) if again else ""
    return "a refreshed story reproduces the saved dashboard exactly", ok, title


def _story_follows_data(folder: Path) -> tuple[str, bool, str]:
    """A tiny data layer whose file changes between refreshes: the text must follow the data, the recipe must not change."""
    data = folder / "data"
    data.mkdir()
    (data / "sales.csv").write_text("region,amount\nnorth,100\nsouth,250\n")
    tools = DataTools(DataCatalog(data), stories=StoryLibrary(folder / "sales_stories"))
    spec = dict(title="Sales total ${/kpi/total|integer}", rows=[[dict(id="total", type="kpi", sql="select sum(amount) from sales"),
                dict(id="note", type="insight", text="North sold ${/data/split/0/amount|integer}.")],
                [dict(id="split", type="table", sql="select region, amount from sales order by region")]])  # fmt: skip
    tools.stories.save("Sales", spec, [])
    tools.stories.refresh("sales", tools)
    (data / "sales.csv").write_text("region,amount\nnorth,400\nsouth,250\nwest,50\n")
    refreshed = tools.stories.refresh("sales", tools)
    surface = Surface(refreshed.messages)
    title, note = surface.text(surface.components["title"]["text"]), surface.text(surface.components["note"]["text"])
    ok = (title == "Sales total 700" and note == "North sold 400." and refreshed.changes == [dict(kpi="total", before=350, after=700)]
          and len(tools.stories.get("sales").versions) == 1)  # fmt: skip
    return (
        "a story's text and KPIs follow new data with no rewrite, and the change is reported",
        ok,
        f"{title} | {note} | {refreshed.changes}",
    )


def _story_replays_setup(stories: StoryLibrary, settings) -> tuple[str, bool, str]:
    setup = [dict(tool="radius_zone", args=dict(lat=19.4386, lon=-99.2029, radius_m=1000, name="story_zone"))]
    inside = "from businesses where coffee and in_zone('story_zone', lat, lon)"
    rows = [
        [
            dict(id="cafes", type="kpi", sql=f"select count(*) {inside}"),
            dict(id="m", type="map", layers=["story_zone"], sql=f"select lat, lon {inside}"),
        ]
    ]
    spec = dict(title="${/kpi/cafes|integer} cafés near Antara", rows=rows)
    stories.save("Cafes near Antara", spec, setup)
    fresh = tools_for(settings)
    refreshed = stories.refresh("cafes_near_antara", fresh)
    cafes = Surface(refreshed.messages).model["kpi"].get("cafes") if refreshed.messages else None
    return (
        "a story's setup steps replay in a fresh session",
        not refreshed.errors and bool(cafes),
        f"{cafes} cafés; errors {refreshed.errors[:1]}",
    )


def _story_versions(tools: DataTools, stories: StoryLibrary) -> tuple[str, bool, str]:
    revised = dict(STORY_SPEC, title="Starbucks: ${/kpi/stores|integer} stores")
    story = stories.save("Starbucks by borough", revised, [])
    refreshed = stories.refresh("starbucks_by_borough", tools)
    title = Surface(refreshed.messages).text(Surface(refreshed.messages).components["title"]["text"])
    ok = len(story.versions) == 2 and title.startswith("Starbucks: ") and refreshed.story.last_refresh["version"] == 2
    return "saving again adds a version and the latest one refreshes", ok, f"{len(story.versions)} versions; {title}"


def _story_broken_is_data(tools: DataTools, stories: StoryLibrary) -> tuple[str, bool, str]:
    stories.save("Broken", dict(title="t", rows=[[dict(id="k", type="kpi", sql="select no_such_column from businesses")]]), [])
    refreshed = stories.refresh("broken", tools)
    recorded = stories.get("broken").last_refresh["errors"]
    return "a broken story fails as data and records why", bool(refreshed.errors) and recorded == refreshed.errors, refreshed.errors[0][:80]


def _recipe_from_trace(tools: DataTools) -> tuple[str, bool, str]:
    trace = [
        dict(tool="radius_zone", args=dict(lat=19.4, lon=-99.1, radius_m=500), result={"zone": "z"}),
        dict(tool="isochrone", args=dict(lat=19.4, lon=-99.1, minutes=10), result={"error": "no maps API"}),
        dict(tool="render_dashboard", args=dict(title="good", rows=[]), result={"errors": []}),
        dict(tool="run_sql", args=dict(sql="select 1"), result={"rows": []}),
        dict(tool="render_dashboard", args=dict(title="broken", rows=[]), result={"errors": ["k: bad"]}),
    ]
    spec, setup = recipe_from_trace(trace)
    ok = spec["title"] == "good" and [step["tool"] for step in setup] == ["radius_zone"]
    return (
        "a story keeps the last clean dashboard and only successful setup steps",
        ok,
        f"{spec['title']}; setup {[step['tool'] for step in setup]}",
    )


def _score_chart(explain: dict | None = None) -> dict:
    chart = dict(id="ranked", type="chart", kind="hbar", x="alcaldia", y="score", sql=SCORE_SQL)
    return dict(title="t", rows=[[dict(chart, explain=explain) if explain else chart]])


def _unexplained_score_warned(tools: DataTools) -> tuple[str, bool, str]:
    bare = tools.call("render_dashboard", _score_chart()).data["warnings"]
    count = tools.call(
        "render_dashboard", dict(title="t", rows=[[dict(id="n", type="chart", kind="hbar", x="alcaldia", y="n", sql=COUNT_SQL)]])
    )
    count = count.data["warnings"]
    ok = len(bare) == 1 and "'score'" in bare[0] and not count
    return "a score shown without its formula is flagged; a plain count is not", ok, (bare or ["no warning"])[0][:90]


def _explanation_renders(tools: DataTools) -> tuple[str, bool, str]:
    term = dict(term="P(businesses)", meaning="percentile of businesses", weight="100%")
    explain = dict(formula="score = 100 × P(businesses)", terms=[term], example=WORKED)
    result = tools.call("render_dashboard", _score_chart(explain))
    broken = tools.call("render_dashboard", _score_chart(dict(explain, example="${/data/ranked/0/missing}"))).data["errors"]
    page = dashboard_html(result.dashboard, embed_plotly=False)
    surface = Surface(result.dashboard)
    worked = surface.text(surface.components["ranked"]["explain"]["example"])
    rendered = 'class="explain"' in page and "P(businesses)" in page
    ok = not result.data["warnings"] and not result.data["errors"] and "Iztapalapa" in worked and "score 100" in worked and rendered
    return (
        "an explanation renders its formula, terms and a bound worked example",
        ok and any("does not resolve" in e for e in broken),
        worked[:90],
    )


def _question_leads(tools: DataTools) -> tuple[str, bool, str]:
    tools.current_question = "Which borough has the most businesses?"
    chart = dict(id="top", type="chart", kind="hbar", x="alcaldia", y="n", sql=COUNT_SQL)
    result = tools.call("render_dashboard", dict(title="${/data/top/0/alcaldia|text} leads", rows=[[chart]]))
    tools.current_question = ""
    surface = Surface(result.dashboard)
    page = dashboard_html(result.dashboard, embed_plotly=False)
    order = surface.root["children"][:2]
    in_page = page.index('class="question"') < page.index('class="answer"') and tools.current_question == "" and "most businesses?" in page
    ok = order == ["question", "title"] and surface.components["title"]["variant"] == "h2" and in_page
    title = surface.text(surface.components["title"]["text"])
    return "the user's question heads the dashboard and the answer follows", ok, f"{order}; {title}"


def _example_clean(tools: DataTools, path: Path) -> tuple[str, bool, str]:
    data = tools.call("render_dashboard", json.loads(path.read_text())).data
    problems = data["errors"] + data["warnings"]
    return f"example {path.stem} compiles with every score explained", not problems, "; ".join(problems)[:100] or "clean"


def _map_spec(map_component: dict) -> dict:
    return dict(title="t", rows=[[dict(id="m", type="map", **map_component)]])


def _a2ui_problems(messages: list[dict]) -> list[str]:
    if [next(iter(set(message) - {"version"})) for message in messages] != ["createSurface", "updateComponents", "updateDataModel"]:
        return ["unexpected message order"]
    if messages[0]["createSurface"]["catalogId"] != CATALOG_ID or any(message["version"] != "1.0" for message in messages):
        return ["wrong version or catalog"]
    surface = Surface(messages)
    dangling = [
        child for component in surface.components.values() for child in component.get("children", []) if child not in surface.components
    ]
    literal_numbers = [
        component_id
        for component_id, component in surface.components.items()
        if component["component"] == "Insight" and re.search(r"\d{2,}", re.sub(r"\$\{[^}]*\}", "", str(component["text"])))
    ]
    return (
        [f"dangling child {child}" for child in dangling]
        + [f"literal number in {item}" for item in literal_numbers]
        + surface.binding_errors()
    )


def _agent_output(agent: DataAgent, question: str) -> str:
    parts = []
    for event in agent.run(question):
        if event["type"] == "answer":
            parts.append(event["text"])
        elif event["type"] == "tool_result" and event["result"].dashboard:
            parts.append(json.dumps(event["result"].data, default=str))
    return " ".join(parts)


def _mentions(text: str, value) -> bool:
    if isinstance(value, str):
        return value.lower() in text.lower()
    numbers = [float(token.replace(",", "")) for token in re.findall(r"-?\d[\d,]*\.?\d*", text)]
    scaled = {number * factor for number in numbers for factor in (1, 1_000, 1_000_000)}
    return any(abs(number - float(value)) <= TOLERANCE * max(abs(float(value)), 1) for number in scaled)


def _golden_cases() -> list[dict]:
    with GOLDEN_FILE.open("rb") as handle:
        return tomllib.load(handle)["case"]


if __name__ == "__main__":
    main()
