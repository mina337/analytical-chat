"""A data story for any table, without an LLM: profile the columns, pick the dimension, measure, time and
location fields, and lay out the standard story (answer → KPIs → hero chart → breakdowns → notes).
It is the offline fallback and the 'overview' starting point for a dataset nobody has described yet."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from .tools import DataTools

HERO_TOP = 12
MAP_SAMPLE = 3000
DIMENSION_DISTINCT = (3, 60)
FALLBACK_DISTINCT = 5000
MAX_LABEL_CHARS = 28
SEGMENT_DISTINCT = (2, 8)
IDEAL_DISTINCT = 15
MAX_NULL_SHARE = 0.5
NOTE_NULL_SHARE = 0.2
YEAR_RANGE = (1900, 2100)
LAT_NAMES = ("lat", "latitude")
LON_NAMES = ("lon", "lng", "long", "longitude")
NUMERIC_TYPES = ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL", "NUMERIC")
WORD = re.compile(r"[a-záéíóúñ0-9_]+")
OFFLINE_NOTE = (
    "_Offline mode: this overview was built from the table's profile, without an LLM. "
    "Add an API key in `config.toml` to ask free-form questions and get dashboards built for them._"
)


@dataclass
class Roles:
    table: str
    labels: dict
    dimension: str | None
    segment: str | None
    measure: str | None
    time: str | None
    lat: str | None
    lon: str | None
    sparse: str | None
    sparse_share: float

    def label(self, column: str | None) -> str:
        return self.labels.get(column, (column or "").replace("_", " "))


def answer_offline(tools: DataTools, question: str) -> Iterator[dict]:
    if re.match(r"(?is)^\s*(select|with)\b", question):
        yield {"type": "tool_call", "name": "run_sql", "args": {"sql": question}}
        result = tools.call("run_sql", {"sql": question})
        yield {"type": "tool_result", "name": "run_sql", "result": result}
        text = result.data.get("error") or f"{result.data['row_count']:,} row(s) — see the table."
        yield {"type": "answer", "text": text}
        return
    table = pick_table(tools, question)
    spec = story_spec(tools, table)
    yield {"type": "tool_call", "name": "render_dashboard", "args": spec}
    result = tools.call("render_dashboard", spec)
    yield {"type": "tool_result", "name": "render_dashboard", "result": result}
    narrative = result.data.get("narrative", {})
    headline = narrative.get("title", f"Overview of {table}")
    yield {"type": "answer", "text": f"**{headline}**\n\n{narrative.get('concentration', '')}\n\n{OFFLINE_NOTE}"}


def pick_table(tools: DataTools, question: str) -> str:
    """The table whose name, description or columns share the most words with the question; else the largest."""
    words = {_stem(word) for word in WORD.findall(question.lower())}
    tables = tools.catalog.tables.values()

    def score(table) -> tuple[int, int]:
        meanings = " ".join(f"{column.name} {column.description}" for column in table.columns)
        vocabulary = {_stem(word) for word in WORD.findall(f"{table.name} {table.description} {meanings}".lower()) if len(word) > 3}
        return len(words & vocabulary), table.rows

    return max(tables, key=score).name


def story_spec(tools: DataTools, table: str) -> dict:
    roles = infer_roles(tools.catalog.profile(table))
    rows = [_kpi_row(roles), _hero_row(roles), _breakdown_row(roles), _map_row(roles), _notes_row(roles)]
    return dict(
        title=_title(roles),
        subtitle=f"Story generated from the `{table}` table · every number is a live query",
        rows=[row for row in rows if row],
    )


def infer_roles(profile: dict) -> Roles:
    columns = profile["columns"]
    rows = max(profile["rows"], 1)
    usable = [column for column in columns if _empty_share(column, rows) <= MAX_NULL_SHARE and not _is_identifier(column, rows)]
    lat = _named(columns, LAT_NAMES)
    lon = _named(columns, LON_NAMES)
    time = next((column["name"] for column in usable if _is_time(column)), None)
    categorical = [column for column in usable if not _is_numeric(column) and column["name"] not in (time,)]
    dimension = _best_dimension(categorical)
    segment = next(
        (
            column["name"]
            for column in categorical
            if SEGMENT_DISTINCT[0] <= (column["distinct"] or 0) <= SEGMENT_DISTINCT[1] and column["name"] != dimension
        ),
        None,
    )
    skip = {lat, lon, time}
    measures = [column for column in usable if _is_numeric(column) and column["name"] not in skip and (column["distinct"] or 0) > 1]
    measure = (sorted(measures, key=lambda column: not column["description"]) or [{"name": None}])[0]["name"]
    sparse_column = max(columns, key=lambda column: column["null_share"] or 0, default=None)
    sparse_share = (sparse_column or {}).get("null_share") or 0
    labels = {column["name"]: _short_label(column) for column in columns}
    return Roles(
        profile["table"], labels, dimension, segment, measure, time, lat, lon,
        sparse_column["name"] if sparse_share >= NOTE_NULL_SHARE else None, sparse_share,
    )  # fmt: skip


def _title(roles: Roles) -> str:
    if not roles.dimension:
        return f"`{roles.table}` at a glance: ${{/kpi/rows|compact}} rows"
    leader = f"${{/data/by_dimension/0/{roles.dimension}}}"
    return f"{leader} leads on {roles.label(roles.dimension)}, with ${{/kpi/top_share|percent}} of all {roles.table}"


def _kpi_row(roles: Roles) -> list[dict]:
    table = _quoted(roles.table)
    row = [_kpi("rows", f"{roles.table.replace('_', ' ').title()} (rows)", f"select count(*) from {table}", "compact")]
    if roles.dimension:
        dimension, label = _quoted(roles.dimension), roles.label(roles.dimension)
        group_sizes = f"select count(*) as n from {table} group by {dimension}"
        row += [
            _kpi("dimension_count", f"{label.capitalize()} count", f"select count(distinct {dimension}) from {table}", "integer"),
            _kpi("top_share", f"Share of the top {label}", f"select max(n) / sum(n) from ({group_sizes})", "percent",
                 caption=f"${{/data/by_dimension/0/{roles.dimension}}}"),
        ]  # fmt: skip
    if roles.measure:
        row.append(
            _kpi("measure_total", f"Total {roles.label(roles.measure)}", f"select sum({_quoted(roles.measure)}) from {table}", "compact")
        )
    return row


def _hero_row(roles: Roles) -> list[dict]:
    if not roles.dimension:
        return []
    table, dimension, label = _quoted(roles.table), _quoted(roles.dimension), roles.label(roles.dimension)
    top_three = f"select count(*) as n from {table} group by {dimension} order by 1 desc limit 3"
    leader, last = "${/data/by_dimension/0/", f"${{/data/by_dimension/{HERO_TOP - 1}/"
    story = (
        f"**{leader}{roles.dimension}}}** is the largest {label} with {leader}rows}} rows. "
        f"The top three together hold ${{/kpi/top3|percent}} of the table; "
        f"the smallest shown ({last}{roles.dimension}}}) has {last}rows}}."
    )
    return [
        _chart("by_dimension", "hbar", f"Rows by {label} (top {HERO_TOP})", roles.dimension, "rows", _count_by(table, dimension), width=2),
        _kpi("top3", f"Top 3 {label} combined", f"select sum(n) / (select count(*) from {table}) from ({top_three})", "percent",
             caption="share of all rows"),
        dict(id="concentration", type="insight", tone="info", title="How concentrated is it?", text=story),
    ]  # fmt: skip


def _breakdown_row(roles: Roles) -> list[dict]:
    table = _quoted(roles.table)
    row = []
    if roles.time:
        time = _quoted(roles.time)
        sql = f"select {time}, count(*) as rows from {table} where {time} is not null group by 1 order by 1"
        row.append(_chart("over_time", "line", f"Rows by {roles.label(roles.time)}", roles.time, "rows", sql, width=2))
    if roles.segment:
        segment = _quoted(roles.segment)
        sql = (
            f"select coalesce(cast({segment} as varchar), '(blank)') as {segment}, count(*) as rows from {table} group by 1 order by 2 desc"
        )
        row.append(_chart("by_segment", "donut", f"Mix by {roles.label(roles.segment)}", roles.segment, "rows", sql))
    if roles.measure and roles.dimension and len(row) < 2:
        measure, dimension = _quoted(roles.measure), _quoted(roles.dimension)
        title = f"Total {roles.label(roles.measure)} by {roles.label(roles.dimension)}"
        sql = f"select {dimension}, sum({measure}) as total from {table} where {dimension} is not null group by 1 order by 2 desc"
        sql += f" limit {HERO_TOP}"
        row.append(_chart("measure_by_dimension", "hbar", title, roles.dimension, "total", sql))
    return row


def _map_row(roles: Roles) -> list[dict]:
    if not (roles.lat and roles.lon):
        return []
    table, color = _quoted(roles.table), roles.segment or roles.dimension
    columns = ", ".join(_quoted(name) for name in dict.fromkeys(filter(None, [roles.lat, roles.lon, color, roles.measure])))
    sql = f"select {columns} from {table} using sample {MAP_SAMPLE} rows (reservoir, 7)"
    title = f"Where they are (random sample of {MAP_SAMPLE:,})"
    return [dict(id="where", type="map", title=title, lat=roles.lat, lon=roles.lon, color=roles.segment, sql=sql)]


def _notes_row(roles: Roles) -> list[dict]:
    notes = []
    if roles.sparse:
        sql = f"select avg(({_quoted(roles.sparse)} is null)::int) from {_quoted(roles.table)}"
        caption = f"`{roles.sparse}` is mostly empty; treat breakdowns by it with care"
        notes.append(_kpi("sparse_share", f"Data note: rows missing {roles.label(roles.sparse)}", sql, "percent", caption=caption))
    next_question = (
        f"Which {roles.label(roles.dimension)} grew fastest" if roles.dimension and roles.time else "What drives the differences"
    )
    text = f"{next_question}? Ask in the chat and I will build a dashboard for that question."
    notes.append(dict(id="next", type="insight", tone="positive", title="Ask next", text=text))
    return notes


def _kpi(component_id: str, title: str, sql: str, value_format: str, caption: str = "") -> dict:
    return dict(id=component_id, type="kpi", title=title, sql=sql, format=value_format, **({"caption": caption} if caption else {}))


def _chart(component_id: str, kind: str, title: str, x: str, y: str, sql: str, width: float = 1) -> dict:
    return dict(id=component_id, type="chart", kind=kind, title=title, x=x, y=y, sql=sql, width=width)


def _count_by(table: str, column: str) -> str:
    present = f"nullif(trim(cast({column} as varchar)), '') is not null"
    return f"select {column}, count(*) as rows from {table} where {present} group by 1 order by 2 desc limit {HERO_TOP}"


def _best_dimension(categorical: list[dict]) -> str | None:
    low, high = DIMENSION_DISTINCT
    candidates = [column for column in categorical if low <= (column["distinct"] or 0) <= high]
    if not candidates:
        candidates = [column for column in categorical if low <= (column["distinct"] or 0) <= FALLBACK_DISTINCT]
    if not candidates:
        return None
    return min(candidates, key=lambda column: (not column["description"], abs((column["distinct"] or 0) - IDEAL_DISTINCT)))["name"]


def _empty_share(column: dict, rows: int) -> float:
    blanks = sum(count for value, count in column.get("top_values", []) if str(value).strip() == "")
    return (column["null_share"] or 0) + blanks / rows


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 4 and word.endswith("s") else word


def _is_identifier(column: dict, rows: int) -> bool:
    name = column["name"].lower()
    return name == "id" or name.endswith("_id") or ((column["distinct"] or 0) >= 0.9 * rows and not _is_numeric(column))


def _is_time(column: dict) -> bool:
    if "DATE" in column["type"] or "TIME" in column["type"]:
        return True
    low, high = (column.get("range") or [None, None])[:2]
    return (
        any(token in column["name"].lower() for token in ("year", "anio", "año"))
        and isinstance(low, (int, float)) and YEAR_RANGE[0] <= low and high is not None and high <= YEAR_RANGE[1]
    )  # fmt: skip


def _is_numeric(column: dict) -> bool:
    return any(token in column["type"] for token in NUMERIC_TYPES)


def _named(columns: list[dict], names: tuple[str, ...]) -> str | None:
    return next((column["name"] for column in columns if column["name"].lower() in names), None)


def _short_label(column: dict) -> str:
    """'borough (one of 16 alcaldías)' → 'borough'; falls back to the column name when there is no short meaning."""
    meaning = re.split(r"[(,;:=]", column.get("description") or "")[0].strip()
    return meaning if 0 < len(meaning) <= MAX_LABEL_CHARS else column["name"].replace("_", " ")


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'
