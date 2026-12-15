"""A region is one city or metro: its data store, area names, distance scale and the words the agent uses for it.
Each region is a file in regions/<key>.toml. Mexico City is the default and the calibration point for all distances."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .config import PROJECT_ROOT, read_config

REGIONS_DIR = PROJECT_ROOT / "regions"
DEFAULT_REGION = "cdmx"
REGION_VARIABLE = "ATLAS_REGION"
DEFAULT_SITE_PLACE = "{neighbourhood}, {district} ({postal_code})"


@dataclass(frozen=True)
class AreaColumns:
    district: str
    district_label: str
    neighbourhood: str
    neighbourhood_label: str
    postal_code: str
    postal_code_label: str


@dataclass(frozen=True)
class Region:
    key: str
    name: str
    short_name: str
    store_dir: Path
    rules_file: Path
    lat_range: tuple[float, float]
    lon_range: tuple[float, float]
    center: tuple[float, float]
    example_point: tuple[float, float]
    example_district: str
    example_neighbourhood: str
    default_area: str
    maps_country: str
    city_aliases: tuple[str, ...]
    sources: str
    not_measured: tuple[str, ...]
    area_hint: str
    brand_hint: str
    distance_scale: float
    lon_stretch: float
    schooling_baseline: float
    schooling_fallback: float
    min_cell_units: int
    min_units_to_rank: int
    min_units_for_whitespace: int
    min_cell_residents: int
    areas: AreaColumns
    site_place: str
    site_layers: str
    districts: tuple[str, ...]
    category_lenses: tuple[tuple[str, str], ...]

    def meters(self, calibrated_meters: float) -> float:
        """A distance tuned for Mexico City, scaled to this region."""
        return calibrated_meters * self.distance_scale

    def lat_degrees(self, calibrated_degrees: float) -> float:
        return calibrated_degrees * self.distance_scale

    def lon_degrees(self, calibrated_degrees: float) -> float:
        return calibrated_degrees * self.distance_scale * self.lon_stretch

    def contains(self, lat: float, lon: float) -> bool:
        return self.lat_range[0] <= lat <= self.lat_range[1] and self.lon_range[0] <= lon <= self.lon_range[1]

    def with_store(self, store_dir: Path | str) -> Region:
        return Region(**{**self.__dict__, "store_dir": Path(store_dir)})


def load_region(key: str | None = None) -> Region:
    """The named region, else $ATLAS_REGION, else config.toml [region] default, else Mexico City."""
    key = key or os.environ.get(REGION_VARIABLE) or read_config().get("region", {}).get("default") or DEFAULT_REGION
    path = REGIONS_DIR / f"{key}.toml"
    if not path.exists():
        raise ValueError(f"Unknown region '{key}'. Available: {', '.join(available_regions())}")
    return _parse(key, read_config(path))


def available_regions() -> list[str]:
    """Regions listed in config.toml [region] available (else every file in regions/) whose store has been built."""
    listed = read_config().get("region", {}).get("available") or sorted(path.stem for path in REGIONS_DIR.glob("*.toml"))
    return [key for key in listed if (load_region(key).store_dir / "micro.parquet").exists()]


def _parse(key: str, raw: dict) -> Region:
    distances, demand, dna, areas = raw.get("distances", {}), raw.get("demand", {}), raw.get("dna", {}), raw["areas"]
    candidates = raw.get("candidates", {})
    return Region(
        key=key,
        name=raw["name"],
        short_name=raw.get("short_name", raw["name"]),
        store_dir=PROJECT_ROOT / raw["store"],
        rules_file=PROJECT_ROOT / raw.get("rules", "RULES.md"),
        lat_range=tuple(raw["lat_range"]),
        lon_range=tuple(raw["lon_range"]),
        center=tuple(raw["center"]),
        example_point=tuple(raw.get("example_point", raw["center"])),
        example_district=raw.get("example_district", ""),
        example_neighbourhood=raw.get("example_neighbourhood", ""),
        default_area=raw["default_area"],
        maps_country=raw.get("maps_country", ""),
        city_aliases=tuple(raw.get("city_aliases", [])),
        sources=raw.get("sources", ""),
        not_measured=tuple(raw.get("not_measured", [])),
        area_hint=raw.get("area_hint", ""),
        brand_hint=raw.get("brand_hint", ""),
        distance_scale=float(distances.get("distance_scale", 1.0)),
        lon_stretch=float(distances.get("lon_stretch", 1.0)),
        schooling_baseline=float(demand.get("schooling_baseline", 11.0)),
        schooling_fallback=float(demand.get("schooling_fallback", 10.5)),
        min_cell_units=int(dna.get("min_cell_units", 10)),
        min_units_to_rank=int(candidates.get("min_units_to_rank", 4)),
        min_units_for_whitespace=int(candidates.get("min_units_for_whitespace", 3)),
        min_cell_residents=int(dna.get("min_cell_residents", 300)),
        site_place=areas.get("site_place", DEFAULT_SITE_PLACE),
        site_layers=raw.get("site_layers", ""),
        areas=AreaColumns(**{name: areas[name] for name in AreaColumns.__dataclass_fields__}),
        districts=tuple(areas.get("districts", [])),
        category_lenses=tuple(raw.get("category_lenses", {}).items()),
    )
