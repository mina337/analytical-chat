"""Where the data chat finds its data layer and context ([data] in config.toml) and which maps service draws the
basemap and answers travel-time questions ([maps]). Defaults point at this project's CDMX store and a keyless basemap."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = PROJECT_ROOT / "config.toml"


@dataclass(frozen=True)
class DataSettings:
    data_dir: Path = PROJECT_ROOT / "data" / "store"
    semantic_file: Path = PROJECT_ROOT / "context" / "semantic.toml"
    rules_file: Path = PROJECT_ROOT / "context" / "RULES.md"
    methods_dir: Path = PROJECT_ROOT / "context" / "methods"
    tables_context_dir: Path = PROJECT_ROOT / "context" / "tables"
    full_schema_up_to: int = 50
    query_memory_file: Path = PROJECT_ROOT / "context" / "query_memory.jsonl"
    stories_dir: Path = PROJECT_ROOT / "context" / "stories"
    name: str = "CDMX business & census data"


@dataclass(frozen=True)
class MapsSettings:
    provider: str = "nextbillion"
    api_key: str = ""
    basemap: str = "carto-positron"
    basemap_key: str = ""
    key_in_shared_pages: bool = False
    country: str = ""
    near: str = ""


def load_data_settings(path: Path = CONFIG_FILE) -> DataSettings:
    section = _read(path).get("data", {})
    defaults = DataSettings()
    return DataSettings(
        data_dir=_project_path(section.get("dir"), defaults.data_dir),
        semantic_file=_project_path(section.get("semantic"), defaults.semantic_file),
        rules_file=_project_path(section.get("rules"), defaults.rules_file),
        methods_dir=_project_path(section.get("methods"), defaults.methods_dir),
        tables_context_dir=_project_path(section.get("tables_context"), defaults.tables_context_dir),
        full_schema_up_to=int(section.get("full_schema_up_to", defaults.full_schema_up_to)),
        query_memory_file=_project_path(section.get("query_memory"), defaults.query_memory_file),
        stories_dir=_project_path(section.get("stories"), defaults.stories_dir),
        name=section.get("name", defaults.name),
    )


def load_maps_settings(path: Path = CONFIG_FILE) -> MapsSettings:
    section = _read(path).get("maps", {})
    known = {name: section[name] for name in MapsSettings.__dataclass_fields__ if name in section}
    return MapsSettings(**known)


def _project_path(value: str | None, default: Path) -> Path:
    if not value:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _read(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("rb") as handle:
        return tomllib.load(handle)
