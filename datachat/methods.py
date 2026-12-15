"""Customer-defined methods: one markdown file per metric or formula in the methods folder (context/methods).

Each file starts with a TOML header between `+++` lines: the name, when to use it, its parameters (default, range,
guidance), what it needs and produces, how to check it, how to show it, and a worked example. The prompt lists only
each method's name and "when to use" line; the agent reads a whole file when a question matches.

Three kinds:
- description: the maths in words; the agent writes the SQL.
- sql: reusable SQL functions in the header, loaded into DuckDB at start-up.
- python: a `<name>.py` beside the file with `run(inputs, parameters, data_dir) -> DataFrame`, run by `run_method`
  in a separate, isolated process. The agent only picks a method and its parameters; it never supplies code.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .sandbox import run_isolated
from .sql_guard import WRITE_KEYWORDS

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

HEADER = re.compile(r"\A\+\+\+\s*\n(.*?)\n\+\+\+\s*\n?(.*)\Z", re.S)
KINDS = ("description", "sql", "python")
PARAMETER_TYPES = {"number": (int, float), "integer": (int,), "string": (str,), "boolean": (bool,), "list": (list,), "object": (dict,)}
SAFE_FUNCTION = re.compile(r"^[a-z][a-z0-9_]*$")


class MethodError(Exception):
    pass


@dataclass
class Method:
    name: str
    kind: str
    when_to_use: str
    path: Path
    header: dict
    body: str
    parameters: dict = field(default_factory=dict)
    inputs: dict = field(default_factory=dict)

    @property
    def code_path(self) -> Path:
        return self.path.with_suffix(".py")

    def details(self) -> dict:
        """The whole method as the agent reads it: header fields plus the explanation."""
        return dict(**{key: value for key, value in self.header.items() if key != "functions"}, functions=self.function_signatures(),
                    explanation=self.body.strip())  # fmt: skip

    def function_signatures(self) -> list[str]:
        return [f"{name}({', '.join(spec['args'])})" for name, spec in self.header.get("functions", {}).items()]


class MethodLibrary:
    def __init__(self, folder: Path | str | None):
        self.folder = Path(folder) if folder else None
        self.methods: dict[str, Method] = {}
        self.problems: list[str] = []
        if self.folder and self.folder.is_dir():
            for path in sorted(self.folder.glob("*.md")):
                if path.name.lower() != "readme.md":
                    self._load(path)

    def prompt_context(self) -> str:
        if not self.methods:
            return ""
        lines = ["Methods (read_method for the full file; python ones run with run_method):"]
        lines.extend(f"- {method.name} [{_kind_label(method)}]: {method.when_to_use}" for method in self.methods.values())
        return "\n".join(lines)

    def register_functions(self, db) -> None:
        """Creates every sql method's functions as DuckDB macros, so any query can call them."""
        for method in self.methods.values():
            for name, spec in method.header.get("functions", {}).items():
                db.execute(f"create or replace macro {name}({', '.join(spec['args'])}) as ({spec['sql']})")

    def get(self, name: str) -> Method:
        if name not in self.methods:
            raise MethodError(f"no method '{name}'; available: {sorted(self.methods)}")
        return self.methods[name]

    def resolve_parameters(self, method: Method, given: dict) -> tuple[dict, list[str]]:
        """The parameters to run with (given values checked against type and range, defaults for the rest), and what was defaulted."""
        unknown = sorted(set(given) - set(method.parameters))
        if unknown:
            raise MethodError(f"{method.name} has no parameter {unknown}; it takes {sorted(method.parameters)}")
        values, defaulted = {}, []
        for name, spec in method.parameters.items():
            if name in given:
                values[name] = _checked(method.name, name, spec, given[name])
            elif "default" in spec:
                values[name], defaulted = spec["default"], [*defaulted, name]
            else:
                raise MethodError(f"{method.name} needs parameter '{name}': {spec.get('guidance', '')}".rstrip(": "))
        return values, defaulted

    def run(self, method: Method, inputs: dict[str, pd.DataFrame], parameters: dict, data_dir: Path) -> tuple[pd.DataFrame, str]:
        if method.kind != "python":
            raise MethodError(f"{method.name} is a {method.kind} method: use it in SQL (see read_method), not run_method")
        _check_inputs(method, inputs)
        return run_isolated(method.code_path, inputs, parameters, data_dir)

    def _load(self, path: Path) -> None:
        try:
            method = _parse(path)
            self.methods[method.name] = method
        except (MethodError, tomllib.TOMLDecodeError, KeyError) as error:
            self.problems.append(f"{path.name}: {error}")


def assumptions_text(method: Method, values: dict, defaulted: list[str]) -> str:
    """One line for the dashboard's Method and assumptions card."""
    parts = [f"{name.replace('_', ' ')} {_shown(value)}{' (default)' if name in defaulted else ''}" for name, value in values.items()]
    return f"{method.header.get('title', method.name)}: " + "; ".join(parts)


def _kind_label(method: Method) -> str:
    return f"sql: {', '.join(method.function_signatures())}" if method.kind == "sql" else method.kind


def _parse(path: Path) -> Method:
    match = HEADER.match(path.read_text())
    if not match:
        raise MethodError("must start with a TOML header between +++ lines")
    header, body = tomllib.loads(match.group(1)), match.group(2)
    name, kind = header["name"], header.get("kind", "description")
    if name != path.stem:
        raise MethodError(f"name '{name}' must match the file name '{path.stem}'")
    if kind not in KINDS:
        raise MethodError(f"kind must be one of {KINDS}, got '{kind}'")
    if kind == "python" and not path.with_suffix(".py").exists():
        raise MethodError(f"python method needs {path.with_suffix('.py').name} beside it")
    for function, spec in header.get("functions", {}).items():
        _check_function(function, spec)
    return Method(name, kind, header["when_to_use"], path, header, body, header.get("parameters", {}), header.get("inputs", {}))


def _check_function(name: str, spec: dict) -> None:
    if not SAFE_FUNCTION.match(name) or not all(SAFE_FUNCTION.match(arg) for arg in spec["args"]):
        raise MethodError(f"function {name}: names must be lower-case snake_case")
    if ";" in spec["sql"] or WRITE_KEYWORDS.search(spec["sql"]):
        raise MethodError(f"function {name}: the body must be one read-only expression")


def _check_inputs(method: Method, inputs: dict[str, pd.DataFrame]) -> None:
    missing = sorted(set(method.inputs) - set(inputs))
    if missing:
        raise MethodError(f"{method.name} needs input tables {missing}: {[method.inputs[name].get('description', '') for name in missing]}")
    for name, spec in method.inputs.items():
        absent = [column for column in spec.get("columns", []) if column not in inputs[name].columns]
        if absent:
            raise MethodError(f"input '{name}' lacks columns {absent}; it has {list(inputs[name].columns)}")


def _checked(method: str, name: str, spec: dict, value):
    kind = spec.get("type", "number")
    if kind == "integer" and isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) != (kind == "boolean") or not isinstance(value, PARAMETER_TYPES.get(kind, (object,))):
        raise MethodError(f"{method}.{name} must be a {kind}, got {value!r}")
    low, high = spec.get("range", (None, None))
    if (low is not None and value < low) or (high is not None and value > high):
        raise MethodError(f"{method}.{name} must be within {spec['range']}, got {value}: {spec.get('guidance', '')}".rstrip(": "))
    if "choices" in spec and value not in spec["choices"]:
        raise MethodError(f"{method}.{name} must be one of {spec['choices']}, got {value!r}")
    return value


def _shown(value) -> str:
    if isinstance(value, dict):
        return ", ".join(f"{key} {item:g}" if isinstance(item, (int, float)) else f"{key} {item}" for key, item in value.items())
    if isinstance(value, list):
        return ", ".join(map(str, value))
    return f"{value:g}" if isinstance(value, (int, float)) and not isinstance(value, bool) else str(value)
