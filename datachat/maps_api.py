"""Live maps services the agent calls on demand: geocoding, travel-time isochrones, directions and travel-time matrices.

`MapsProvider` is the seam: tools depend on it, not on a vendor. `GoogleProvider` uses Google Maps Platform (Geocoding,
Directions, Distance Matrix, Isochrones); `NextBillionProvider` uses NextBillion.ai. Requests are cached per process,
and failures raise `MapsError` with a message that never contains the API key."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from .settings import MapsSettings

REQUEST_TIMEOUT_S = 20
GEOCODE_LIMIT = 5
ERROR_BODY_CHARS = 300
MAX_MATRIX_ELEMENTS = 100

NEXTBILLION_URL = "https://api.nextbillion.io"
NEXTBILLION_MAX_MINUTES = 40
NEXTBILLION_MAX_METERS = 60000
NEXTBILLION_POLYLINE_PRECISION = 6

GOOGLE_MAPS_URL = "https://maps.googleapis.com/maps/api"
GOOGLE_ISOCHRONES_URL = "https://isochrones.googleapis.com/v1/isochrones:generate"
GOOGLE_POLYLINE_PRECISION = 5
GOOGLE_MAX_DRIVE_MINUTES = 60
GOOGLE_MAX_ACTIVE_MINUTES = 120
GOOGLE_LEGACY_MODES = {"car": "driving", "walk": "walking", "bike": "bicycling"}
GOOGLE_ISOCHRONE_MODES = {"car": "DRIVE", "walk": "WALK", "bike": "BICYCLE", "motorcycle": "TWO_WHEELER"}
GOOGLE_MATRIX_MAX_SIDE = 25


class MapsError(Exception):
    pass


@dataclass
class Place:
    name: str
    lat: float
    lon: float
    address: str = ""
    category: str = ""
    score: float | None = None


@dataclass
class Reach:
    geometry: dict
    minutes: float | None
    meters: float | None
    mode: str


@dataclass
class Directions:
    coordinates: list[list[float]]
    distance_m: float
    duration_s: float
    legs: list[dict]


@dataclass
class Trip:
    """One origin → destination cell of a travel-time matrix; None values mean no route was found."""

    duration_s: float | None
    distance_m: float | None


@dataclass
class HttpRequest:
    url: str
    params: dict = field(default_factory=dict)
    body: dict | None = None
    headers: dict = field(default_factory=dict)


Fetch = Callable[[HttpRequest], dict]


class MapsProvider(Protocol):
    name: str

    def geocode(self, query: str, near: tuple[float, float] | None = None) -> list[Place]: ...

    def isochrone(self, lat: float, lon: float, minutes: float | None, meters: float | None, mode: str) -> Reach: ...

    def directions(self, stops: list[tuple[float, float]], mode: str) -> Directions: ...

    def travel_times(self, origins: list[tuple[float, float]], destinations: list[tuple[float, float]], mode: str) -> list[list[Trip]]: ...


def provider_from(settings: MapsSettings, fetch: Fetch | None = None) -> MapsProvider | None:
    """The configured provider, or None when no key is set (the agent then has no live maps tools)."""
    if not settings.api_key:
        return None
    providers = {"google": GoogleProvider, "nextbillion": NextBillionProvider}
    if settings.provider not in providers:
        raise MapsError(f"unknown maps provider '{settings.provider}'; supported: {sorted(providers)}")
    return providers[settings.provider](settings, CachedClient(fetch or http_send))


class CachedClient:
    """Sends each distinct request once per process; the key is left out of the cache key and out of errors."""

    def __init__(self, fetch: Fetch):
        self._fetch = fetch
        self._cache: dict[str, dict] = {}

    def send(self, request: HttpRequest, secret: str) -> dict:
        visible = {name: value for name, value in request.params.items() if value != secret}
        cache_key = json.dumps([request.url, sorted(visible.items()), request.body], sort_keys=True, default=str)
        if cache_key not in self._cache:
            self._cache[cache_key] = self._fetch(request)
        return self._cache[cache_key]


class GoogleProvider:
    """Google Maps Platform: Geocoding, Directions and Distance Matrix (web services) and the Isochrones API."""

    name = "google"

    def __init__(self, settings: MapsSettings, client: CachedClient):
        self.settings = settings
        self._client = client

    def geocode(self, query: str, near: tuple[float, float] | None = None) -> list[Place]:
        params = dict(address=query)
        if self.settings.country:
            params["components"] = f"country:{self.settings.country}"
        results = self._get("/geocode/json", params).get("results", [])[:GEOCODE_LIMIT]
        return [_google_place(result) for result in results]

    def isochrone(self, lat: float, lon: float, minutes: float | None, meters: float | None, mode: str) -> Reach:
        if meters or not minutes:
            raise MapsError("Google isochrones are by travel time only; give minutes, or use radius_zone for a distance")
        travel_mode = _google_mode(GOOGLE_ISOCHRONE_MODES, mode)
        limit = GOOGLE_MAX_DRIVE_MINUTES if travel_mode in ("DRIVE", "TWO_WHEELER") else GOOGLE_MAX_ACTIVE_MINUTES
        _bounded(minutes, limit, "minutes")
        body = dict(
            location=dict(latitude=lat, longitude=lon), travelMode=travel_mode, travelDuration=f"{round(minutes * 60)}s",
            travelDirection="FROM", polygonFidelity="HIGH", enableSmoothing=False,
            routingPreference="TRAFFIC_AWARE" if travel_mode in ("DRIVE", "TWO_WHEELER") else "TRAFFIC_UNAWARE",
        )  # fmt: skip
        headers = {"X-Goog-Api-Key": self.settings.api_key, "X-Goog-FieldMask": "*", "Content-Type": "application/json"}
        response = self._client.send(HttpRequest(GOOGLE_ISOCHRONES_URL, body=body, headers=headers), self.settings.api_key)
        geometry = (response.get("isochrone") or {}).get("geoJson")
        if not geometry or geometry.get("type") not in ("Polygon", "MultiPolygon") or not geometry.get("coordinates"):
            raise MapsError("the isochrone service returned no polygon for this point; check that it is near a road")
        return Reach(geometry, minutes, None, mode)

    def directions(self, stops: list[tuple[float, float]], mode: str) -> Directions:
        params = dict(origin=_point(*stops[0]), destination=_point(*stops[-1]), mode=_google_mode(GOOGLE_LEGACY_MODES, mode))
        if len(stops) > 2:
            params["waypoints"] = "|".join(_point(*stop) for stop in stops[1:-1])
        if params["mode"] == "driving":
            params["departure_time"] = "now"
        routes = self._get("/directions/json", params).get("routes", [])
        if not routes:
            raise MapsError("no route found between these points")
        legs = routes[0].get("legs", [])
        durations = [_value(leg.get("duration_in_traffic") or leg.get("duration")) for leg in legs]
        distances = [_value(leg.get("distance")) for leg in legs]
        summary = [
            dict(distance_km=round(meters / 1000, 2), duration_min=round(seconds / 60, 1)) for meters, seconds in zip(distances, durations)
        ]
        coordinates = decode_polyline(routes[0].get("overview_polyline", {}).get("points", ""), GOOGLE_POLYLINE_PRECISION)
        return Directions(coordinates, sum(distances), sum(durations), summary)

    def travel_times(self, origins: list[tuple[float, float]], destinations: list[tuple[float, float]], mode: str) -> list[list[Trip]]:
        travel_mode = _google_mode(GOOGLE_LEGACY_MODES, mode)
        if len(origins) > GOOGLE_MATRIX_MAX_SIDE:
            raise MapsError(f"at most {GOOGLE_MATRIX_MAX_SIDE} origins per request")
        rows: list[list[Trip]] = [[] for _ in origins]
        batch = max(1, min(GOOGLE_MATRIX_MAX_SIDE, MAX_MATRIX_ELEMENTS // len(origins)))
        for start in range(0, len(destinations), batch):
            params = dict(origins="|".join(_point(*origin) for origin in origins), mode=travel_mode,
                          destinations="|".join(_point(*destination) for destination in destinations[start : start + batch]))  # fmt: skip
            if travel_mode == "driving":
                params["departure_time"] = "now"
            for row, response_row in zip(rows, self._get("/distancematrix/json", params).get("rows", [])):
                row.extend(_google_trip(element) for element in response_row.get("elements", []))
        return rows

    def _get(self, path: str, params: dict) -> dict:
        request = HttpRequest(f"{GOOGLE_MAPS_URL}{path}", {**params, "key": self.settings.api_key})
        body = self._client.send(request, self.settings.api_key)
        status = body.get("status", "OK")
        if status not in ("OK", "ZERO_RESULTS"):
            raise MapsError(f"google {path.split('/')[1]}: {status} {body.get('error_message', '')}".strip())
        return body


class NextBillionProvider:
    name = "nextbillion"

    def __init__(self, settings: MapsSettings, client: CachedClient):
        self.settings = settings
        self._client = client

    def geocode(self, query: str, near: tuple[float, float] | None = None) -> list[Place]:
        params = dict(q=query, limit=GEOCODE_LIMIT)
        focus = near or _parse_point(self.settings.near)
        if focus:
            params["at"] = _point(*focus)
        if self.settings.country:
            params["in"] = f"countryCode:{self.settings.country}"
        items = self._get("/geocode", params).get("items", [])
        return [_nextbillion_place(item) for item in items if item.get("position")]

    def isochrone(self, lat: float, lon: float, minutes: float | None, meters: float | None, mode: str) -> Reach:
        params = dict(coordinates=_point(lat, lon), mode=mode, polygons="true", denoise=1)
        if minutes:
            params["contours_minutes"] = _bounded(minutes, NEXTBILLION_MAX_MINUTES, "minutes")
        else:
            params["contours_meters"] = _bounded(meters, NEXTBILLION_MAX_METERS, "meters")
        features = [item for item in self._get("/isochrone/json", params).get("features", []) if _is_polygon(item.get("geometry"))]
        if not features:
            raise MapsError("the isochrone service returned no polygon for this point; check that it is on a road network")
        return Reach(_merged(features), minutes, meters, mode)

    def directions(self, stops: list[tuple[float, float]], mode: str) -> Directions:
        params = dict(origin=_point(*stops[0]), destination=_point(*stops[-1]), mode=mode, geometry="polyline6")
        if len(stops) > 2:
            params["waypoints"] = "|".join(_point(*stop) for stop in stops[1:-1])
        routes = self._get("/directions/json", params).get("routes", [])
        if not routes:
            raise MapsError("no route found between these points")
        route = routes[0]
        legs = [
            dict(distance_km=round(_value(leg.get("distance")) / 1000, 2), duration_min=round(_value(leg.get("duration")) / 60, 1))
            for leg in route.get("legs", [])
        ]
        coordinates = decode_polyline(route.get("geometry", ""), NEXTBILLION_POLYLINE_PRECISION)
        return Directions(coordinates, float(route.get("distance", 0)), float(route.get("duration", 0)), legs)

    def travel_times(self, origins: list[tuple[float, float]], destinations: list[tuple[float, float]], mode: str) -> list[list[Trip]]:
        params = dict(origins="|".join(_point(*origin) for origin in origins), mode=mode,
                      destinations="|".join(_point(*destination) for destination in destinations))  # fmt: skip
        rows = self._get("/distancematrix/json", params).get("rows", [])
        return [[_nextbillion_trip(cell) for cell in row.get("elements", [])] for row in rows]

    def _get(self, path: str, params: dict) -> dict:
        request = HttpRequest(f"{NEXTBILLION_URL}{path}", {**params, "key": self.settings.api_key})
        body = self._client.send(request, self.settings.api_key)
        status = str(body.get("status", "Ok"))
        if status.lower() not in ("ok", "200"):
            raise MapsError(f"{self.name} {path}: {body.get('msg') or status}")
        return body


def http_send(request: HttpRequest) -> dict:
    url = f"{request.url}?{urllib.parse.urlencode(request.params)}" if request.params else request.url
    data = json.dumps(request.body).encode() if request.body is not None else None
    prepared = urllib.request.Request(url, data=data, headers={"Accept": "application/json", **request.headers})
    try:
        with urllib.request.urlopen(prepared, timeout=REQUEST_TIMEOUT_S) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")[:ERROR_BODY_CHARS]
        raise MapsError(f"HTTP {error.code} from {urllib.parse.urlparse(request.url).path}: {detail}") from None
    except (urllib.error.URLError, TimeoutError) as error:
        raise MapsError(f"could not reach the maps service: {getattr(error, 'reason', error)}") from None


def decode_polyline(encoded: str, precision: int) -> list[list[float]]:
    """Google's encoded-polyline format to [lon, lat] pairs (GeoJSON order)."""
    coordinates, index, lat, lon, factor = [], 0, 0, 0, 10**precision
    while index < len(encoded):
        deltas = []
        for _ in range(2):
            shift, result = 0, 0
            while True:
                byte = ord(encoded[index]) - 63
                index += 1
                result |= (byte & 0x1F) << shift
                shift += 5
                if byte < 0x20:
                    break
            deltas.append(~(result >> 1) if result & 1 else result >> 1)
        lat, lon = lat + deltas[0], lon + deltas[1]
        coordinates.append([lon / factor, lat / factor])
    return coordinates


def _google_place(result: dict) -> Place:
    location = result["geometry"]["location"]
    return Place(name=result.get("formatted_address", ""), lat=float(location["lat"]), lon=float(location["lng"]),
                 address=result.get("formatted_address", ""), category=", ".join(result.get("types", [])[:2]))  # fmt: skip


def _google_trip(element: dict) -> Trip:
    if element.get("status") != "OK":
        return Trip(None, None)
    return Trip(_value(element.get("duration_in_traffic") or element.get("duration")), _value(element.get("distance")))


def _google_mode(modes: dict, mode: str) -> str:
    if mode not in modes:
        raise MapsError(f"mode '{mode}' is not supported by Google here; use one of {sorted(modes)}")
    return modes[mode]


def _nextbillion_place(item: dict) -> Place:
    position = item["position"]
    categories = item.get("categories") or [{}]
    return Place(
        name=item.get("title", ""), lat=float(position["lat"]), lon=float(position["lng"]),
        address=(item.get("address") or {}).get("label", ""), category=categories[0].get("name", ""),
        score=(item.get("scoring") or {}).get("queryScore"),
    )  # fmt: skip


def _nextbillion_trip(cell: dict) -> Trip:
    if not cell.get("duration"):
        return Trip(None, None)
    return Trip(_value(cell.get("duration")), _value(cell.get("distance")))


def _merged(features: list[dict]) -> dict:
    polygons = []
    for feature in features:
        geometry = feature["geometry"]
        polygons += geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    return {"type": "Polygon", "coordinates": polygons[0]} if len(polygons) == 1 else {"type": "MultiPolygon", "coordinates": polygons}


def _is_polygon(geometry: dict | None) -> bool:
    return bool(geometry) and geometry.get("type") in ("Polygon", "MultiPolygon")


def _bounded(value: float | None, limit: float, unit: str) -> str:
    if not value or value <= 0 or value > limit:
        raise MapsError(f"{unit} must be between 0 and {limit:g} for this provider, got {value}")
    return f"{value:g}"


def _value(item) -> float:
    return float(item.get("value", 0) if isinstance(item, dict) else item or 0)


def _point(lat: float, lon: float) -> str:
    return f"{float(lat):.6f},{float(lon):.6f}"


def _parse_point(text: str) -> tuple[float, float] | None:
    try:
        lat, lon = (float(part) for part in text.split(","))
        return lat, lon
    except ValueError:
        return None
