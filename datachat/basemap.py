"""The map underneath every dashboard map. `[maps] basemap` is a Plotly style name (keyless, e.g. carto-positron),
a MapLibre style URL or an XYZ raster tile URL; `{key}` in a URL is replaced by the maps API key. A shared page
never carries the key unless `key_in_shared_pages` is on: it falls back to the keyless default."""

from __future__ import annotations

from dataclasses import dataclass

from .settings import MapsSettings

DEFAULT_STYLE = "carto-positron"
KEY_PLACEHOLDER = "{key}"
RASTER_STYLE = "white-bg"


@dataclass(frozen=True)
class Basemap:
    style: str = DEFAULT_STYLE
    raster: str = ""
    attribution: str = ""

    @property
    def layout_style(self) -> str:
        return RASTER_STYLE if self.raster else self.style

    def layers(self) -> list[dict]:
        """A raster basemap is the bottom map layer; a vector style needs none."""
        if not self.raster:
            return []
        return [dict(sourcetype="raster", source=[self.raster], below="traces", sourceattribution=self.attribution)]


DEFAULT_BASEMAP = Basemap()


def basemap_from(settings: MapsSettings, shared: bool = False) -> Basemap:
    template = settings.basemap.strip() or DEFAULT_STYLE
    key = settings.basemap_key or settings.api_key
    if KEY_PLACEHOLDER in template and (not key or (shared and not settings.key_in_shared_pages)):
        return DEFAULT_BASEMAP
    url = template.replace(KEY_PLACEHOLDER, key)
    if _is_raster(url):
        return Basemap(raster=url, attribution=_attribution(url))
    return Basemap(style=url)


def _is_raster(url: str) -> bool:
    return all(token in url for token in ("{z}", "{x}", "{y}"))


def _attribution(url: str) -> str:
    host = url.split("//", 1)[-1].split("/", 1)[0]
    return f"© {host}"
