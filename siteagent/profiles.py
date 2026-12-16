from __future__ import annotations

import math

import pandas as pd

from .areas import AreaResolver
from .brand_dna import BrandDNA
from .features import CatchmentIndex
from .geo import meters, normalize_text, street_without_unit
from .huff import MarketModel
from .store import DataStore, counts

H9_CELL_KM2 = 0.1053
IGNORED_STREETS = ("NINGUNO", "SIN NOMBRE")
EJE_PATTERN = r"^(\d+ (?:Poniente|Oriente|Norte|Sur)\b)"
STREET_WINDOW_DEGREES = 0.0015
BUSINESS_WINDOW_DEGREES = 0.004
CONFIDENCE_BLOCK_DEGREES = 0.004
CONFIDENCE_BUSINESS_DEGREES = 0.003


class SiteDescriber:
    def __init__(self, store: DataStore, areas: AreaResolver, catchments: CatchmentIndex, dna: BrandDNA, market: MarketModel):
        self.store = store
        self.areas = areas
        self.catchments = catchments
        self.dna = dna
        self.market = market
        self.region = store.region
        self._city_activity_share: pd.Series | None = None

    def profile_site(self, lat: float, lon: float, brand: str | None = None, radius: float | None = None) -> dict:
        radius = radius or self.catchments.radius
        catchment = self.catchments.catchment([lat], [lon], radius)
        features = self.catchments.features(catchment)
        totals = catchment.iloc[0]
        nearby = self._businesses_within(lat, lon, radius)
        profile = dict(
            lat=lat,
            lon=lon,
            radius_m=radius,
            corner=self.nearest_streets(lat, lon),
            businesses=int(totals.units),
            daytime_workers=int(totals.workers),
            office_workers=int(totals.office_workers),
            residents=int(totals.pobtot),
            coffee_shops=int(totals.coffee),
            hotels=int(totals.n_hotel),
            culture=int(totals.n_culture),
            universities=int(totals.n_higher_ed),
            avg_schooling=_rounded(features.schooling.iat[0], 1),
            car_share=_rounded(features.car_share.iat[0], 2),
            nearest_transit=self.catchments.nearest_transit(lat, lon),
            top_categories=counts(nearby.activity).head(6).to_dict(),
            brands_nearby=nearby[nearby.brand != ""].groupby("brand").distance.min().round().astype(int).sort_values().to_dict(),
            confidence=self.data_confidence(lat, lon),
        )
        if brand:
            profile.update(self._brand_view(lat, lon, brand, features))
        return profile

    def area_profile(self, query: str) -> dict:
        area = self.areas.resolve(query)
        micro, businesses, city = area.micro, self.areas.businesses_in(area), self.store.businesses
        activity_counts = counts(businesses.activity)
        km2 = micro.h9.nunique() * H9_CELL_KM2
        return dict(
            area=area.name,
            kind=area.kind,
            cells=len(micro),
            approx_km2=round(km2, 2),
            businesses=len(businesses),
            per_km2=int(len(businesses) / max(km2, 0.01)),
            city_per_km2=int(len(city) / (self.store.micro.h9.nunique() * H9_CELL_KM2)),
            daytime_workers=int(businesses.workers.sum()),
            residents=int(micro.pobtot.sum()),
            avg_schooling=round(float(micro.school_x.sum() / max(micro.p15_w.sum(), 1)), 1),
            city_avg_schooling=round(float(self.store.micro.school_x.sum() / self.store.micro.p15_w.sum()), 1),
            car_share=round(float(micro.vph_autom.sum() / max(micro.vivpar_hab.sum(), 1)), 2),
            street_vendor_share=round(float((businesses.unit_type == "Semifijo").mean()), 3),
            opened_since_2024=round(_share(businesses.year >= 2024), 3),
            transit_nodes=int(micro.transit.sum()),
            specialities=_specialities(businesses, self._city_share(), activity_counts),
            top_activities=activity_counts.head(8).to_dict(),
            brands=counts(businesses[businesses.brand != ""].brand).to_dict(),
            top_streets=counts(street_without_unit(businesses.street.astype("str").str.title())).head(6).to_dict(),
            top_centers=_named_centers(businesses),
        )

    def compare_sites(self, points: list[tuple[float, float]], brand: str) -> dict:
        sites = []
        for lat, lon in points:
            profile = self.profile_site(lat, lon, brand)
            profile.pop("top_categories", None)
            sites.append(profile)
        radius = self.catchments.radius
        overlaps = [_overlap(i, j, points[i], points[j], radius) for i in range(len(points)) for j in range(i + 1, len(points))]
        return dict(sites=sites, overlaps=overlaps)

    def nearest_streets(self, lat: float, lon: float) -> str:
        nearby = self.store.businesses_near(lat, lon, self.region.lat_degrees(STREET_WINDOW_DEGREES))
        if not len(nearby):
            return f"{lat:.5f}, {lon:.5f}"
        nearby = nearby.assign(distance=meters(lat, lon, nearby.lat, nearby.lon)).sort_values("distance").head(40)
        streets = street_without_unit(nearby.street.astype("str").fillna("").str.title())
        street_names = streets.str.replace(EJE_PATTERN, r"Eje \1", regex=True)
        by_distance = nearby.groupby(street_names).distance.min().sort_values()
        names = _distinct_streets(by_distance.index)[:2]
        return " & ".join(names) if names else f"{lat:.5f}, {lon:.5f}"

    def data_confidence(self, lat: float, lon: float) -> str:
        """A/B/C from census geocoding precision, DENUE freshness and stacked (shared-coordinate) records."""
        blocks = self.store.blocks
        block_window = self.region.lat_degrees(CONFIDENCE_BLOCK_DEGREES)
        nearby_blocks = blocks[(abs(blocks.lat - lat) < block_window) & (abs(blocks.lon - lon) < block_window)]
        nearby = self.store.businesses_near(lat, lon, self.region.lat_degrees(CONFIDENCE_BUSINESS_DEGREES))
        block_precision = float((nearby_blocks.geo == "block").mean()) if len(nearby_blocks) else 0
        freshness = _share(nearby.year >= 2023) if len(nearby) else 0
        stacked = float(nearby.groupby(["lat", "lon"]).size().gt(10).sum() > 3) if len(nearby) else 0
        score = 0.5 * block_precision + 0.4 * min(freshness / 0.4, 1) + 0.1 * (1 - stacked)
        return "A" if score >= 0.75 else ("B" if score >= 0.5 else "C")

    def _city_share(self) -> pd.Series:
        if self._city_activity_share is None:
            share = self.store.businesses.activity.value_counts(normalize=True)
            self._city_activity_share = share[share > 0].rename(index=str)
        return self._city_activity_share

    def _brand_view(self, lat: float, lon: float, brand: str, features: pd.DataFrame) -> dict:
        _, percentile = self.dna.fit_score(brand, features)
        capture = self.market.capture([lat], [lon], brand).iloc[0]
        own = self.store.brand_stores(brand)
        return dict(
            brand=brand,
            fit_percentile=round(float(percentile[0]) * 100),
            drivers=self.dna.explain(brand, features.iloc[0]),
            huff_captured=round(float(capture.captured)),
            huff_cannibalised=round(float(capture.cannibalised)),
            cannibalisation_ratio=round(float(capture.cannib_ratio), 2),
            nearest_own_m=int(meters(lat, lon, own.lat, own.lon).min()) if len(own) else None,
        )

    def _businesses_within(self, lat: float, lon: float, radius: float) -> pd.DataFrame:
        nearby = self.store.businesses_near(lat, lon, self.region.lat_degrees(BUSINESS_WINDOW_DEGREES)).copy()
        nearby["distance"] = meters(lat, lon, nearby.lat, nearby.lon)
        return nearby[nearby.distance <= radius]


def _specialities(businesses: pd.DataFrame, city_share: pd.Series, activity_counts: pd.Series) -> list[dict]:
    """Location quotient: an activity's share here divided by its share city-wide (min. 15 establishments)."""
    quotient = (counts(businesses.activity, normalize=True) / city_share).dropna()
    quotient = quotient[activity_counts.reindex(quotient.index).fillna(0) >= 15].sort_values(ascending=False)
    return [
        dict(activity=activity, lq=round(float(value), 1), n=int(activity_counts[activity])) for activity, value in quotient.head(8).items()
    ]


def _named_centers(businesses: pd.DataFrame) -> dict:
    named = businesses[businesses.center_name.notna() & (businesses.center_name != "SIN NOMBRE")]
    return counts(named.center_name.astype("str").str.title()).head(5).to_dict()


def _distinct_streets(names) -> list[str]:
    seen, distinct = set(), []
    for name in names:
        key = normalize_text(name)
        extends_chosen = any(key.startswith(chosen + " ") for chosen in seen)
        if name and key not in seen and key not in IGNORED_STREETS and not extends_chosen:
            seen.add(key)
            distinct.append(name)
    return distinct


def _overlap(i: int, j: int, first: tuple[float, float], second: tuple[float, float], radius: float) -> dict:
    """Share of one circular catchment covered by the other (lens area / circle area)."""
    distance = float(meters(*first, *second))
    if distance >= 2 * radius:
        share = 0.0
    else:
        lens = 2 * radius * radius * math.acos(distance / (2 * radius)) - distance / 2 * math.sqrt(
            4 * radius * radius - distance * distance
        )
        share = lens / (math.pi * radius * radius)
    return dict(a=i + 1, b=j + 1, distance_m=int(distance), catchment_overlap=round(share, 2))


def _share(mask: pd.Series) -> float:
    """Share of True among known values; 0 when nothing is known (a region without opening dates)."""
    value = mask.mean()
    return 0.0 if pd.isna(value) else float(value)


def _rounded(value, digits: int):
    return round(float(value), digits) if pd.notna(value) else None
