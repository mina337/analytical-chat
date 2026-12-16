from __future__ import annotations

import re
import unicodedata

import numpy as np

EARTH_RADIUS_M = 6371000.0
UNIT_SUFFIX = r"(?i)\s+(?:ste|suite|unit|apt|bldg|building|fl|floor|rm|room|spc)\b.*$|\s*#.*$"


def meters(lat1, lon1, lat2, lon2):
    """Equirectangular distance in metres; accurate to well under 1% at city scale."""
    lat1, lon1, lat2, lon2 = map(np.asarray, (lat1, lon1, lat2, lon2))
    east = np.radians(lon2 - lon1) * np.cos(np.radians((lat1 + lat2) / 2))
    north = np.radians(lat2 - lat1)
    return EARTH_RADIUS_M * np.hypot(east, north)


def normalize_text(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().upper()
    return re.sub(r"[^A-Z0-9 ]", " ", ascii_text).strip()


def street_without_unit(streets):
    """'N Watson Rd Ste 147' → 'N Watson Rd': suite, unit and '#' numbers make one street look like several."""
    return streets.str.replace(UNIT_SUFFIX, "", regex=True).str.strip()


def clean_store_name(name: str) -> str:
    return re.sub(r"^\s*\d+\s+", "", str(name)).title()


def spaced_indices(lat, lon, count: int, min_spacing_m: float) -> list[int]:
    """Greedy pick, in the given order, of up to `count` points at least `min_spacing_m` apart."""
    chosen: list[int] = []
    for i in range(len(lat)):
        if all(meters(lat[i], lon[i], lat[j], lon[j]) >= min_spacing_m for j in chosen):
            chosen.append(i)
        if len(chosen) == count:
            break
    return chosen
