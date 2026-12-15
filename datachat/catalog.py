"""The data layer: every Parquet/CSV file in a folder becomes a read-only DuckDB view, described by an optional
semantic file (table and column meanings, hints) so the agent can answer questions about data it has never seen.

Two extras make location SQL short and fast: built-in distance functions (dist_m, within_m), and named queries that a
dashboard computes once and every component reads as a table."""

from __future__ import annotations

import fnmatch
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pandas as pd

from .sql_guard import read_only_problem

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

FILE_READERS = {".parquet": "read_parquet", ".csv": "read_csv_auto", ".tsv": "read_csv_auto", ".json": "read_json_auto"}
DUCKDB_MEMORY_LIMIT = "512MB"
MAX_RESULT_ROWS = 5000
SAMPLE_ROWS = 3
TOP_VALUES = 5
LOW_CARDINALITY = 50
EARTH_RADIUS_M = 6371008.8
METRES_PER_DEGREE_LAT = 111320.0
BOUNDING_BOX_SLACK = 1.01
SAFE_NAME = re.compile(r"^[a-z][a-z0-9_]{0,62}$")
SQL_FUNCTIONS = {
    "dist_m(lat1, lon1, lat2, lon2)": (
        "great-circle distance in metres between two points",
        f"2 * {EARTH_RADIUS_M} * asin(sqrt(power(sin(radians(lat2 - lat1) / 2), 2)"
        " + cos(radians(lat1)) * cos(radians(lat2)) * power(sin(radians(lon2 - lon1) / 2), 2)))",
    ),
    "within_m(lat1, lon1, lat2, lon2, metres)": (
        "true when the points are at most `metres` apart; its bounding box lets joins run as fast range joins",
        f"lat2 between lat1 - metres / {METRES_PER_DEGREE_LAT} * {BOUNDING_BOX_SLACK}"
        f" and lat1 + metres / {METRES_PER_DEGREE_LAT} * {BOUNDING_BOX_SLACK}"
        f" and lon2 between lon1 - metres / ({METRES_PER_DEGREE_LAT} * cos(radians(lat1))) * {BOUNDING_BOX_SLACK}"
        f" and lon1 + metres / ({METRES_PER_DEGREE_LAT} * cos(radians(lat1))) * {BOUNDING_BOX_SLACK}"
        " and dist_m(lat1, lon1, lat2, lon2) <= metres",
    ),
}


@dataclass
class Column:
    name: str
    type: str
    description: str = ""


@dataclass
class Table:
    name: str
    rows: int
    columns: list[Column]
    description: str = ""
    hints: list[str] = field(default_factory=list)


class DataCatalog:
    def __init__(self, data_dir: str | Path, semantic_file: str | Path | None = None):
        self.data_dir = Path(data_dir)
        self.semantic = _read_semantic(semantic_file)
        self.db = duckdb.connect(config={"memory_limit": DUCKDB_MEMORY_LIMIT, "threads": 2})
        self.tables: dict[str, Table] = {}
        for path in sorted(self.data_dir.iterdir()):
            if path.suffix.lower() in FILE_READERS and path.stat().st_size > 0 and self._wanted(path.stem):
                self._register(path)
        self.named: dict[str, str] = {}
        for signature, (_, body) in SQL_FUNCTIONS.items():
            self.db.execute(f"create or replace macro {signature} as {body}")
        self.db.execute(f"set allowed_directories = ['{self.data_dir.resolve().as_posix()}/']")
        self.db.execute("set enable_external_access = false")

    def query(self, sql: str, limit: int = MAX_RESULT_ROWS) -> pd.DataFrame:
        problem = read_only_problem(sql)
        if problem:
            raise PermissionError(problem)
        return self.db.execute(f"select * from ({sql.strip().rstrip(';')}) as result limit {int(limit)}").df()

    def materialize(self, name: str, sql: str) -> dict:
        """Runs a read-only query once and keeps the result as a temporary table `name` that later queries read."""
        problem = read_only_problem(sql) or self._name_problem(name)
        if problem:
            raise PermissionError(problem)
        started = time.perf_counter()
        self.db.execute(f'create or replace temp table "{name}" as select * from ({sql.strip().rstrip(";")}) as result')
        self.named[name] = sql
        rows, columns = self.db.execute(f'select count(*) from "{name}"').fetchone()[0], self.db.execute(f'describe "{name}"').fetchall()
        return dict(rows=rows, columns=[column[0] for column in columns], ms=round(1000 * (time.perf_counter() - started)))

    def register_frame(self, name: str, frame: pd.DataFrame) -> None:
        """Keeps a result computed outside SQL (a method, a travel-time matrix) as a table that queries can read."""
        problem = self._name_problem(name)
        if problem:
            raise PermissionError(problem)
        self.db.register(name, frame)
        self.named[name] = "(computed outside SQL)"

    def profile(self, table_name: str) -> dict:
        """Column-by-column profile: type, meaning, null share, distinct count, range or most common values."""
        table = self.tables[table_name]
        columns = [self._profile_column(table, column) for column in table.columns]
        sample = self.db.execute(f'select * from "{table.name}" using sample {SAMPLE_ROWS} rows').df()
        return dict(
            table=table.name, rows=table.rows, description=table.description, hints=table.hints,
            columns=columns, sample=sample.to_dict("records"),
        )  # fmt: skip

    def overview(self) -> list[dict]:
        return [
            dict(table=table.name, rows=table.rows, description=table.description, columns=[column.name for column in table.columns])
            for table in self.tables.values()
        ]

    def prompt_context(self, full_schema_up_to: int = 50) -> str:
        """The schema for the system prompt: every column while the catalog is small; past `full_schema_up_to` tables only
        table names and descriptions, and the agent finds columns with search_catalog and describe_table."""
        if len(self.tables) > full_schema_up_to:
            return self._table_list()
        lines = [self.semantic.get("description", "")]
        for table in self.tables.values():
            lines.append(f"\n### {table.name} ({table.rows:,} rows) — {table.description}")
            lines.extend(
                f"- {column.name} {column.type}{': ' + column.description if column.description else ''}" for column in table.columns
            )
            lines.extend(f"- hint: {hint}" for hint in table.hints)
        lines.append("\n### SQL functions (built in)")
        lines.extend(f"- {signature}: {meaning}" for signature, (meaning, _) in SQL_FUNCTIONS.items())
        return "\n".join(line for line in lines if line is not None).strip()

    def _table_list(self) -> str:
        lines = [
            self.semantic.get("description", ""),
            f"\n### {len(self.tables)} tables (find columns with search_catalog, then describe_table)",
        ]
        lines.extend(
            f"- {table.name} ({table.rows:,} rows){' — ' + table.description if table.description else ''}"
            for table in self.tables.values()
        )
        lines.append("\n### SQL functions (built in)")
        lines.extend(f"- {signature}: {meaning}" for signature, (meaning, _) in SQL_FUNCTIONS.items())
        return "\n".join(lines).strip()

    def _wanted(self, stem: str) -> bool:
        """`include` and `exclude` in the semantic file take names or patterns (sales_*), as Nao's per-schema filters do."""
        name = stem.lower()
        include, exclude = self.semantic.get("include", ["*"]), self.semantic.get("exclude", [])
        return any(fnmatch.fnmatch(name, pattern) for pattern in include) and not any(fnmatch.fnmatch(name, pattern) for pattern in exclude)

    def _register(self, path: Path) -> None:
        name = path.stem.lower().replace("-", "_").replace(" ", "_")
        source = f"{FILE_READERS[path.suffix.lower()]}('{path.resolve().as_posix()}')"
        meta = self.semantic.get("tables", {}).get(name, {})
        view = meta.get("view", "select * from {source}").replace("{source}", source)
        self.db.execute(f'create view "{name}" as {view}')
        meanings = meta.get("columns", {})
        hidden = set(meta.get("hide", []))
        described = self.db.execute(f'describe "{name}"').fetchall()
        columns = [Column(row[0], row[1], meanings.get(row[0], "")) for row in described if row[0] not in hidden]
        rows = self.db.execute(f'select count(*) from "{name}"').fetchone()[0]
        self.tables[name] = Table(name, rows, columns, meta.get("description", ""), meta.get("hints", []))

    def _name_problem(self, name: str) -> str | None:
        if not SAFE_NAME.match(name):
            return f"query id '{name}' must be lower-case snake_case starting with a letter"
        if name in self.tables:
            return f"query id '{name}' is already a table; pick another id"
        return None

    def _profile_column(self, table: Table, column: Column) -> dict:
        quoted = f'"{column.name}"'
        nulls, distinct = self.db.execute(
            f'select avg(({quoted} is null)::int), approx_count_distinct({quoted}) from "{table.name}"'
        ).fetchone()
        info = dict(name=column.name, type=column.type, description=column.description, null_share=round(nulls or 0, 3), distinct=distinct)
        if _is_numeric(column.type) or "DATE" in column.type or "TIME" in column.type:
            low, high = self.db.execute(f'select min({quoted}), max({quoted}) from "{table.name}"').fetchone()
            info["range"] = [low, high]
        elif (distinct and distinct <= LOW_CARDINALITY) or column.type == "VARCHAR":
            counts = f'select {quoted} as value, count(*) as n from "{table.name}" where {quoted} is not null group by 1'
            top = self.db.execute(f"{counts} order by 2 desc limit {TOP_VALUES}").fetchall()
            info["top_values"] = [[str(value)[:60], n] for value, n in top]
        return info


def _is_numeric(column_type: str) -> bool:
    return any(token in column_type for token in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL", "NUMERIC"))


def _read_semantic(path: str | Path | None) -> dict:
    if not path or not Path(path).exists():
        return {}
    with Path(path).open("rb") as handle:
        return tomllib.load(handle)
