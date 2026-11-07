"""Deterministic intent router used when no LLM key is set; also the backbone of the golden-question evals."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass, field

from . import answers
from .tools import Toolbox

ALCALDIAS = [
    "Álvaro Obregón", "Azcapotzalco", "Benito Juárez", "Coyoacán", "Cuajimalpa de Morelos", "Cuauhtémoc",
    "Gustavo A. Madero", "Iztacalco", "Iztapalapa", "La Magdalena Contreras", "Miguel Hidalgo", "Milpa Alta",
    "Tláhuac", "Tlalpan", "Venustiano Carranza", "Xochimilco",
]  # fmt: skip
CATEGORY_LENSES = [
    (r"caf[eé]|coffee", "Starbucks"),
    (r"convenience|tiendita|minisuper", "Oxxo"),
    (r"pharma|farmacia|drugstore", "Farmacias del Ahorro"),
    (r"pizza", "Domino's"),
    (r"gym|fitness", "Smart Fit"),
    (r"burger", "Burger King"),
]
COORDINATES = re.compile(r"(19\.\d+)\s*,\s*(-99\.\d+)")
POSTAL_CODE = re.compile(r"(?<![\.\d])(\d{4,5})(?![\.\d])")
PLACE_AFTER_PREPOSITION = re.compile(
    r"\b(?:in|near|around|en|for)\s+"
    r"([A-ZÁÉÍÓÚÑ][\wÁÉÍÓÚÑáéíóúñ\.]*(?:\s+(?:de\s+|del\s+|la\s+)?[A-ZÁÉÍÓÚÑ][\wÁÉÍÓÚÑáéíóúñ\.]*)*)"
)
CITY_WORDS = re.compile(r"\b(cdmx|mexico city|the city|city-?wide)\b")
TOP_K = re.compile(r"\btop\s*(\d+)|\b(\d+)\s+(?:sites|locations|places|spots|stores)")
INTENTS = {
    "what_if": r"what if|competitor|simulate|opens? at|rival",
    "dna": r"\bdna\b|drive|what makes|why does|pattern|where does .* (open|locate)|success",
    "whitespace": r"white ?space|gap|untapped|under-?served|missing|no .* nearby",
    "lookalike": r"lookalike|look like|similar|like (its|their) best",
    "count": r"how many|count|number of|cuant",
    "chart": r"chart|plot|graph|breakdown|mix",
    "rank": r"where|best|rank|open|site|location|recommend|top|should",
}


@dataclass
class ParsedQuestion:
    text: str
    brand: str | None
    area: str | None
    points: list[tuple[float, float]] = field(default_factory=list)
    k: int = 5

    def asks(self, intent: str) -> bool:
        return re.search(INTENTS[intent], self.text) is not None


class OfflinePlanner:
    def __init__(self, toolbox: Toolbox):
        self.toolbox = toolbox

    def run(self, question: str, prefs: dict | None = None) -> Iterator[dict]:
        prefs = prefs or {}
        outputs = []
        for name, arguments in self.plan(question, prefs):
            if name == "rank_sites":
                _apply_ranking_prefs(arguments, prefs)
            yield {"type": "tool_call", "name": name, "args": arguments}
            result = self.toolbox.call(name, arguments)
            outputs.append((name, result))
            yield {"type": "tool_result", "name": name, "result": result}
        yield {"type": "answer", "text": answers.compose(outputs)}

    def plan(self, question: str, prefs: dict | None = None) -> list[tuple[str, dict]]:
        prefs = prefs or {}
        parsed = self.parse(question)
        parsed.brand = parsed.brand or prefs.get("brand")
        parsed.area = parsed.area or prefs.get("area")
        return self._point_plan(parsed) or self._brand_plan(parsed) or self._area_plan(parsed) or [("list_brands", {})]

    def parse(self, question: str) -> ParsedQuestion:
        text = _plain(question)
        brand = self._find_brand(text)
        return ParsedQuestion(
            text=text,
            brand=brand,
            area=self._find_area(question, text, brand),
            points=[(float(lat), float(lon)) for lat, lon in COORDINATES.findall(question)],
            k=_requested_count(text),
        )

    def count_sql(self, text: str, brand: str | None, area: str) -> str:
        where = self._area_filter(area)
        if brand and not re.search(r"caf[eé]s?\b|coffee shops", text):
            return f"select brand, count(*) as stores from businesses where brand = '{brand}' and {where} group by 1"
        if re.search(r"caf[eé]|coffee", text):
            return f"select count(*) as coffee_shops, count(*) filter (where brand <> '') as chain from businesses where coffee and {where}"
        if re.search(r"vendor|semifij|street stall", text):
            return f"select count(*) as street_vendors from businesses where unit_type = 'Semifijo' and {where}"
        return f"select count(*) as businesses, sum(workers) as workers from businesses where {where}"

    def mix_sql(self, area: str) -> str:
        return f"select activity, count(*) as n from businesses where {self._area_filter(area)} group by 1 order by 2 desc limit 12"

    def _point_plan(self, parsed: ParsedQuestion) -> list | None:
        points, brand = parsed.points, parsed.brand
        if points and brand and parsed.asks("what_if"):
            who = "brand" if re.search(r"(we|i) open|own store|new " + _plain(brand), parsed.text) else "competitor"
            return [("simulate_opening", dict(lat=points[0][0], lon=points[0][1], brand=brand, who=who))]
        if len(points) >= 2 and brand:
            return [("compare_sites", dict(points=[list(point) for point in points[:5]], brand=brand))]
        if points:
            return [("profile_site", dict(lat=points[0][0], lon=points[0][1], **({"brand": brand} if brand else {})))]
        return None

    def _brand_plan(self, parsed: ParsedQuestion) -> list | None:
        brand, area = parsed.brand, parsed.area
        if brand and parsed.asks("dna"):
            return [("brand_dna", dict(brand=brand))]
        if brand and area and parsed.asks("whitespace"):
            return [("find_whitespace", dict(area=area, brand=brand))]
        if brand and area and parsed.asks("lookalike"):
            return [("lookalikes", dict(brand=brand, area=area))]
        return None

    def _area_plan(self, parsed: ParsedQuestion) -> list | None:
        brand, area = parsed.brand, parsed.area
        if area and parsed.asks("count"):
            return [("run_sql", dict(sql=self.count_sql(parsed.text, brand, area)))]
        if area and parsed.asks("chart"):
            chart = dict(sql=self.mix_sql(area), kind="bar", x="activity", y="n", title=f"Top activities – {area}")
            return [("make_chart", chart)]
        if brand and area and parsed.asks("rank"):
            return [("area_profile", dict(area=area)), ("rank_sites", dict(area=area, brand=brand, k=parsed.k))]
        if area:
            return [("area_profile", dict(area=area))]
        if brand:
            return [("brand_dna", dict(brand=brand))]
        return None

    def _find_brand(self, text: str) -> str | None:
        for brand in sorted(self.toolbox.engine.brands, key=len, reverse=True):
            plain = _plain(brand)
            if plain in text or plain.replace("-", "") in text.replace("-", ""):
                return brand
        return next((brand for pattern, brand in CATEGORY_LENSES if re.search(pattern, text)), None)

    def _find_area(self, question: str, text: str, brand: str | None) -> str | None:
        known_postal_codes = set(self.toolbox.engine.micro.cp)
        for code in POSTAL_CODE.findall(question):
            if code.zfill(5) in known_postal_codes and not re.fullmatch(r"20\d\d", code):
                return code.zfill(5)
        alcaldia = next((name for name in ALCALDIAS if _plain(name) in text), None)
        if alcaldia:
            return alcaldia
        place = PLACE_AFTER_PREPOSITION.search(question)
        if place and (not brand or _plain(place.group(1)) != _plain(brand)):
            return place.group(1)
        return "CDMX" if CITY_WORDS.search(text) else None

    def _area_filter(self, query: str) -> str:
        area = self.toolbox.engine.resolve_area(query)
        cells = ",".join(f"'{cell}'" for cell in area.micro.h10)
        if area.kind == "postal_code":
            return f"cp = '{area.name.split()[-1]}' and h10 in ({cells})"
        if area.kind == "alcaldia":
            return f"alcaldia = '{area.name}'"
        if area.kind == "city":
            return "true"
        return f"h10 in ({cells})"


def _apply_ranking_prefs(arguments: dict, prefs: dict) -> None:
    if prefs.get("weights"):
        arguments["weights"] = prefs["weights"]
    if prefs.get("min_brand_m") is not None:
        arguments["min_brand_m"] = prefs["min_brand_m"]


def _requested_count(text: str) -> int:
    found = TOP_K.search(text)
    return int(next(group for group in found.groups() if group)) if found else 5


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
