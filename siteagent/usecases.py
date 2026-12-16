"""A use case is one kind of site being chosen (last-mile station, distribution center, data center), defined in
usecases/<key>.toml: weighted criteria over the shared site grid, hard gates, the spacing between picks, and which
learned market pattern describes where such sites already are.

A region can replace any of these in [regions.<region>] of the same file: Mexico City is denser, its distances shorter
and its data sources different, so it carries its own criteria and gates. Without one, the top-level rules apply."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache

from .config import PROJECT_ROOT, read_config

USE_CASES_DIR = PROJECT_ROOT / "usecases"
DIRECTIONS = ("higher", "lower", "near")


@dataclass(frozen=True)
class Criterion:
    key: str
    label: str
    feature: str
    direction: str
    weight: float
    scale_km: float = 1.0


@dataclass(frozen=True)
class Gate:
    feature: str
    max: float
    label: str


@dataclass(frozen=True)
class UseCase:
    key: str
    name: str
    short_name: str
    summary: str
    spacing_km: float
    pattern: str
    pattern_note: str
    landmarks: tuple[str, ...]
    not_measured: tuple[str, ...]
    aliases: tuple[str, ...]
    criteria: tuple[Criterion, ...]
    gates: tuple[Gate, ...]
    examples: tuple[str, ...]

    def default_weights(self) -> dict[str, float]:
        return {criterion.key: criterion.weight for criterion in self.criteria}


@cache
def use_cases(region_key: str | None = None) -> dict[str, UseCase]:
    """Every use case, with the region's own rules where it has them."""
    return {path.stem: _parse(path.stem, _for_region(read_config(path), region_key)) for path in sorted(USE_CASES_DIR.glob("*.toml"))}


def use_case(key: str, region_key: str | None = None) -> UseCase:
    """By key (datacenter), name or alias (data center, last-mile)."""
    wanted = key.strip().lower()
    for candidate in use_cases(region_key).values():
        names = {candidate.key, candidate.name.lower(), candidate.short_name.lower(), *candidate.aliases}
        if wanted in names or wanted.replace(" ", "_") == candidate.key:
            return candidate
    raise ValueError(f"Unknown use case '{key}'. Available: {', '.join(use_cases())}")


def use_case_in_text(text: str) -> UseCase | None:
    """The use case a question is about; more specific aliases (last-mile) win over general ones (warehouse)."""
    found = [(len(alias), case) for case in use_cases().values() for alias in case.aliases if re.search(rf"\b{re.escape(alias)}", text)]
    return max(found, key=lambda pair: pair[0])[1] if found else None


def _for_region(raw: dict, region_key: str | None) -> dict:
    return {**raw, **raw.get("regions", {}).get(region_key or "", {})}


def _parse(key: str, raw: dict) -> UseCase:
    criteria = tuple(Criterion(**item) for item in raw["criteria"])
    unknown = [criterion.key for criterion in criteria if criterion.direction not in DIRECTIONS]
    if unknown:
        raise ValueError(f"usecases/{key}.toml: direction must be one of {DIRECTIONS} (criteria {unknown})")
    return UseCase(
        key=key,
        name=raw["name"],
        short_name=raw.get("short_name", raw["name"]),
        summary=raw.get("summary", ""),
        spacing_km=float(raw.get("spacing_km", 5)),
        pattern=raw.get("pattern", ""),
        pattern_note=raw.get("pattern_note", ""),
        landmarks=tuple(raw.get("landmarks", [])),
        not_measured=tuple(raw.get("not_measured", [])),
        aliases=tuple(alias.lower() for alias in raw.get("aliases", [])),
        criteria=criteria,
        gates=tuple(Gate(**item) for item in raw.get("gates", [])),
        examples=tuple(raw.get("examples", [])),
    )
