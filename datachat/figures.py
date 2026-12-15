"""Plotly figures for the Chart and Map components, shared by the Streamlit and HTML renderers.

Maps are interactive MapLibre maps on real tiles (pan, scroll to zoom, hover popups); the basemap comes from
`[maps]` in config.toml. Context outlines, zones and routes are map layers under the data."""

from __future__ import annotations

import math

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .basemap import DEFAULT_BASEMAP, Basemap
from .theme import FONT, GRID, SEQUENTIAL, SERIES, SURFACE, TEXT_PRIMARY, TEXT_SECONDARY

CHART_HEIGHT = 340
MAP_HEIGHT = 440
MAP_WIDTH_ESTIMATE = 640
LEGEND_ALLOWANCE = 90
FIT_MARGIN_ZOOM = 0.3
MAX_CATEGORIES = 8
MARGIN = dict(l=8, r=8, t=8, b=8)
MAX_LABELLED_POINTS = 20
LABELLED_LEADERS = 4
AREA_BINS = 5
AREA_CATEGORIES = 7
AREA_FILL_OPACITY = 0.7
POINT_OPACITY = 0.8
HOVER_FIELDS = 6
OVERLAY_COLORS = ["#0b0b0b", "#eb6834", "#1baf7a"]
LAYER_COLORS = ["#6250d6", "#e34948", "#008300", "#eda100"]
ZONE_FILL_OPACITY = 0.12
ZONE_LINE_WIDTH = 2
ROUTE_LINE_WIDTH = 4
HIDDEN_FIELDS = {"h3", "lat", "lon", "points"}
CONTEXT_LINE = "#b3b1ab"
CONTEXT_LINE_WIDTH = 1
VIEW_PADDING = 0.08
MIN_VIEW_SPAN = 0.004
MIN_ZOOM, MAX_ZOOM = 3, 16
TILE_SIZE = 256
INTERACTIVE_MAP_CONFIG = {"displayModeBar": False, "scrollZoom": True, "responsive": True}
STATIC_CHART_CONFIG = {"displayModeBar": False, "responsive": True}


def component_figures(surface, component: dict, basemap: Basemap = DEFAULT_BASEMAP) -> list[tuple[str, go.Figure]]:
    """The figures behind one Chart or Map component, one per tab: a chart with a map view gets a Chart and a Map tab."""
    context = surface.context(component)
    if component["component"] == "Chart":
        frame = surface.frame(component)
        figures = [("Chart", chart_figure(component["kind"], frame, component["x"], component.get("y"), component.get("color")))]
        if "map" in component.get("views", []):
            features = surface.features(component)
            map_tab = area_map_figure(features, value=component.get("y"), label=component["x"], context=context, basemap=basemap)
            figures.append(("Map", map_tab))
        return figures
    overlay, layers = surface.overlay(component), surface.layers(component)
    if component.get("kind", "points") == "points":
        figure = map_figure(surface.frame(component), component.get("lat", "lat"), component.get("lon", "lon"), component.get("color"),
                            component.get("size"), overlay, context, layers, basemap)  # fmt: skip
        return [("Map", figure)]
    features = surface.features(component)
    figure = area_map_figure(features, component.get("value"), component.get("color"), component.get("label"), overlay, context,
                             layers, basemap)  # fmt: skip
    return [("Map", figure)]


def plot_config(tab_name: str) -> dict:
    """Maps zoom with the scroll wheel; charts don't, so scrolling the page never zooms a bar chart by accident."""
    return INTERACTIVE_MAP_CONFIG if tab_name == "Map" else STATIC_CHART_CONFIG


def chart_figure(kind: str, frame: pd.DataFrame, x: str, y: str | None = None, color: str | None = None) -> go.Figure:
    y = y or _first_numeric(frame, exclude=x)
    builders = {
        "bar": _bar, "hbar": _hbar, "line": _line, "area": _area, "pie": _donut, "donut": _donut,
        "scatter": _scatter, "histogram": _histogram, "treemap": _treemap,
    }  # fmt: skip
    figure = builders.get(kind, _bar)(frame, x, y, color)
    return _styled(figure, legend=bool(color) or kind in ("pie", "donut"))


def map_figure(
    frame: pd.DataFrame,
    lat: str = "lat",
    lon: str = "lon",
    color: str | None = None,
    size: str | None = None,
    overlay: pd.DataFrame | None = None,
    context: list[dict] | None = None,
    layers: list[dict] | None = None,
    basemap: Basemap = DEFAULT_BASEMAP,
) -> go.Figure:
    hover = [column for column in frame.columns if column not in (lat, lon)][:HOVER_FIELDS]
    figure = px.scatter_map(
        frame, lat=lat, lon=lon, color=color, size=size, size_max=14, hover_data=hover,
        color_discrete_sequence=SERIES, color_continuous_scale=SEQUENTIAL,
    )  # fmt: skip
    figure.update_traces(marker=dict(opacity=POINT_OPACITY))
    _add_overlays(figure, overlay)
    bounds = _bounds([*frame[lon], *_layer_longitudes(layers)], [*frame[lat], *_layer_latitudes(layers)])
    return _tile_layout(figure, basemap, bounds, context, layers, legend=bool(color) or (overlay is not None and not overlay.empty))


def area_map_figure(
    features: list[dict],
    value: str | None = None,
    color: str | None = None,
    label: str | None = None,
    overlay: pd.DataFrame | None = None,
    context: list[dict] | None = None,
    layers: list[dict] | None = None,
    basemap: Basemap = DEFAULT_BASEMAP,
) -> go.Figure:
    """Filled shapes (named areas or H3 cells) coloured by class, each with its own hover popup."""
    properties = pd.DataFrame([feature["properties"] for feature in features])
    groups = _category_groups(properties, color) if color and color in properties else _value_groups(properties, value)
    fields = [column for column in properties.columns if column not in HIDDEN_FIELDS and column != label][:HOVER_FIELDS]
    popups = [_popup(row, label, fields) for row in properties.to_dict("records")]
    figure = go.Figure()
    for name, fill, members in groups:
        figure.add_trace(_shape_trace([features[index] for index in members], [popups[index] for index in members], name, fill))
        figure.add_trace(_legend_swatch(name, fill))
    _add_overlays(figure, overlay)
    corners = [point for feature in features for ring in _rings(feature["geometry"]) for point in ring]
    bounds = _bounds([point[0] for point in corners], [point[1] for point in corners])
    legend_title = None if color else value
    return _tile_layout(figure, basemap, bounds, context, layers, legend=True, legend_title=legend_title)


def _tile_layout(
    figure: go.Figure, basemap: Basemap, bounds, context: list[dict] | None, layers: list[dict] | None,
    legend: bool, legend_title: str | None = None,
) -> go.Figure:  # fmt: skip
    centre, zoom = _view(bounds)
    map_layers = [*basemap.layers(), *_context_layers(context), *_zone_and_route_layers(layers or [])]
    for trace in _layer_markers(layers or []):
        figure.add_trace(trace)
    figure.update_layout(
        map=dict(style=basemap.layout_style, center=centre, zoom=zoom, layers=map_layers),
        height=MAP_HEIGHT, margin=MARGIN, font=dict(family=FONT, color=TEXT_PRIMARY, size=12),
        paper_bgcolor="rgba(0,0,0,0)", showlegend=legend or bool(layers), hovermode="closest",
        legend=dict(orientation="h", y=-0.02, title=dict(text=legend_title or ""), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )  # fmt: skip
    return figure


def _shape_trace(features: list[dict], popups: list[str], name: str, fill: str) -> go.Choroplethmap:
    collection = {"type": "FeatureCollection", "features": features}
    return go.Choroplethmap(
        geojson=collection, locations=[feature["id"] for feature in features], featureidkey="id", z=[1] * len(features),
        colorscale=[[0, fill], [1, fill]], showscale=False, marker=dict(line=dict(color=SURFACE, width=0.6)),
        hovertext=popups, hoverinfo="text", name=name, legendgroup=name, showlegend=False,
    )  # fmt: skip


def _legend_swatch(name: str, fill: str) -> go.Scattermap:
    """Shape traces can't draw a legend entry, so an empty marker trace in the same group stands in for them."""
    return go.Scattermap(lat=[None], lon=[None], mode="markers", marker=dict(size=12, color=fill), name=name, legendgroup=name,
                         hoverinfo="skip")  # fmt: skip


def _add_overlays(figure: go.Figure, overlay: pd.DataFrame | None) -> None:
    for index, (name, points) in enumerate(_overlay_layers(overlay)):
        hover = points["label"].astype(str) if "label" in points else None
        figure.add_trace(go.Scattermap(
            lat=points["lat"], lon=points["lon"], mode="markers", name=name, hovertext=hover,
            hoverinfo="text+name" if hover is not None else "name",
            marker=dict(size=9, color=OVERLAY_COLORS[index % len(OVERLAY_COLORS)]),
        ))  # fmt: skip


def _overlay_layers(overlay: pd.DataFrame | None) -> list[tuple[str, pd.DataFrame]]:
    if overlay is None or overlay.empty:
        return []
    layers = overlay["layer"].astype(str) if "layer" in overlay else pd.Series("points", index=overlay.index)
    return [(str(name), points) for name, points in overlay.groupby(layers, sort=False)]


def _context_layers(context: list[dict] | None) -> list[dict]:
    if not context:
        return []
    source = {"type": "FeatureCollection", "features": context}
    return [dict(sourcetype="geojson", source=source, type="line", color=CONTEXT_LINE, line=dict(width=CONTEXT_LINE_WIDTH),
                 below="traces")]  # fmt: skip


def _zone_and_route_layers(layers: list[dict]) -> list[dict]:
    """Zones as a tinted fill with an outline, routes as a thick line; all under the data so points stay clickable."""
    drawn = []
    for index, feature in enumerate(layers):
        style = dict(sourcetype="geojson", source={"type": "FeatureCollection", "features": [feature]},
                     color=LAYER_COLORS[index % len(LAYER_COLORS)], below="traces")  # fmt: skip
        if feature["properties"]["kind"] == "zone":
            drawn.append(dict(style, type="fill", opacity=ZONE_FILL_OPACITY))
            drawn.append(dict(style, type="line", line=dict(width=ZONE_LINE_WIDTH)))
        else:
            drawn.append(dict(style, type="line", line=dict(width=ROUTE_LINE_WIDTH)))
    return drawn


def _layer_markers(layers: list[dict]) -> list[go.Scattermap]:
    """A marker at each zone's origin and each route's stops, named after the layer, so it has a legend entry and a popup."""
    markers = []
    for index, feature in enumerate(layers):
        properties = feature["properties"]
        points = [properties["origin"]] if properties["kind"] == "zone" else properties["stops"]
        markers.append(go.Scattermap(
            lat=[point[0] for point in points], lon=[point[1] for point in points], mode="markers", name=properties["label"],
            marker=dict(size=13, color=LAYER_COLORS[index % len(LAYER_COLORS)]), hovertext=properties["label"], hoverinfo="text",
        ))  # fmt: skip
    return markers


def _layer_longitudes(layers: list[dict] | None) -> list[float]:
    return [point[0] for point in _layer_points(layers)]


def _layer_latitudes(layers: list[dict] | None) -> list[float]:
    return [point[1] for point in _layer_points(layers)]


def _layer_points(layers: list[dict] | None) -> list[list[float]]:
    points = []
    for feature in layers or []:
        geometry = feature["geometry"]
        points += geometry["coordinates"] if geometry["type"] == "LineString" else [point for ring in _rings(geometry) for point in ring]
    return points


def _bounds(xs: list[float], ys: list[float]) -> tuple[float, float, float, float]:
    xs, ys = [x for x in xs if _is_number(x)], [y for y in ys if _is_number(y)]
    if not xs or not ys:
        return -180.0, 180.0, -60.0, 75.0
    pad_x = max((max(xs) - min(xs)) * VIEW_PADDING, MIN_VIEW_SPAN / 2)
    pad_y = max((max(ys) - min(ys)) * VIEW_PADDING, MIN_VIEW_SPAN / 2)
    return min(xs) - pad_x, max(xs) + pad_x, min(ys) - pad_y, max(ys) + pad_y


def _view(bounds: tuple[float, float, float, float]) -> tuple[dict, float]:
    """Centre and zoom that fit the bounds in the map's drawing area (Web Mercator), with a little room to spare."""
    west, east, south, north = bounds
    zoom_x = math.log2(360 / (east - west) * MAP_WIDTH_ESTIMATE / TILE_SIZE)
    zoom_y = math.log2(2 * math.pi / (_mercator_y(north) - _mercator_y(south)) * (MAP_HEIGHT - LEGEND_ALLOWANCE) / TILE_SIZE)
    zoom = max(MIN_ZOOM, min(MAX_ZOOM, min(zoom_x, zoom_y) - FIT_MARGIN_ZOOM))
    return dict(lat=(north + south) / 2, lon=(east + west) / 2), round(zoom, 2)


def _mercator_y(latitude: float) -> float:
    return math.log(math.tan(math.pi / 4 + math.radians(latitude) / 2))


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _value_groups(properties: pd.DataFrame, value: str | None) -> list[tuple[str, str, list[int]]]:
    """Up to five quantile classes of `value`, light to dark, each named by its range."""
    value = value if value in properties else _first_numeric(properties, exclude="")
    if value is None:
        return [("areas", _rgba(SEQUENTIAL[2]), list(range(len(properties))))]
    numbers = pd.to_numeric(properties[value], errors="coerce")
    edges = sorted(set(numbers.quantile([step / AREA_BINS for step in range(AREA_BINS + 1)]).round(6)))
    if len(edges) < 2:
        return [(_format_number(edges[0]) if edges else value, _rgba(SEQUENTIAL[3]), list(range(len(properties))))]
    classes = pd.cut(numbers, edges, include_lowest=True, labels=False)
    palette = SEQUENTIAL[-(len(edges) - 1) :] if len(edges) - 1 < len(SEQUENTIAL) else SEQUENTIAL
    return [
        (f"{_format_number(edges[index])}–{_format_number(edges[index + 1])}", _rgba(palette[index]), list(classes[classes == index].index))
        for index in range(len(edges) - 1)
        if (classes == index).any()
    ]


def _category_groups(properties: pd.DataFrame, color: str) -> list[tuple[str, str, list[int]]]:
    ranked = properties[color].astype(str).value_counts().index.tolist()
    kept = ranked[:AREA_CATEGORIES]
    names = properties[color].astype(str).where(properties[color].astype(str).isin(kept), "Other")
    order = [*kept, "Other"] if len(ranked) > AREA_CATEGORIES else kept
    return [(name, _rgba(SERIES[index % len(SERIES)]), list(names[names == name].index)) for index, name in enumerate(order)]


def _popup(row: dict, label: str | None, fields: list[str]) -> str:
    heading = f"<b>{row[label]}</b><br>" if label and label in row else ""
    return heading + "<br>".join(f"{field.replace('_', ' ')}: {_format_number(row[field])}" for field in fields)


def _rings(geometry: dict) -> list[list]:
    polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    return [polygon[0] for polygon in polygons]


def _format_number(value) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value != value:
        return str(value)
    if abs(value) >= 1000:
        for threshold, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
            if abs(value) >= threshold:
                return f"{value / threshold:.1f}".rstrip("0").rstrip(".") + suffix
    return f"{value:,.2f}".rstrip("0").rstrip(".") if not float(value).is_integer() else f"{int(value):,}"


def _rgba(hex_color: str, alpha: float = AREA_FILL_OPACITY) -> str:
    red, green, blue = (int(hex_color[index : index + 2], 16) for index in (1, 3, 5))
    return f"rgba({red},{green},{blue},{alpha})"


def _bar(frame, x, y, color):
    figure = px.bar(frame, x=x, y=y, color=color, color_discrete_sequence=SERIES)
    figure.update_traces(marker_line_width=0)
    return figure


def _hbar(frame, x, y, color):
    figure = px.bar(frame, x=y, y=x, color=color, orientation="h", color_discrete_sequence=SERIES)
    figure.update_layout(yaxis=dict(autorange="reversed", title=None))
    return figure


def _line(frame, x, y, color):
    figure = px.line(frame, x=x, y=y, color=color, color_discrete_sequence=SERIES, markers=len(frame) <= 24)
    figure.update_traces(line_width=2)
    return figure


def _area(frame, x, y, color):
    return px.area(frame, x=x, y=y, color=color, color_discrete_sequence=SERIES)


def _donut(frame, x, y, color):
    folded = _fold_other(frame, x, y)
    figure = px.pie(folded, names=x, values=y, hole=0.55, color_discrete_sequence=SERIES)
    figure.update_traces(textinfo="percent", marker=dict(line=dict(color=SURFACE, width=2)), sort=False)
    return figure


def _scatter(frame, x, y, color):
    """With few points, the leaders on each axis get a direct label; every point keeps its name in the tooltip."""
    names = next((column for column in frame.columns if frame[column].dtype == object and column not in (x, y, color)), None)
    labelled = frame
    if names and len(frame) <= MAX_LABELLED_POINTS:
        leaders = set(frame.nlargest(LABELLED_LEADERS, y).index) | set(frame.nlargest(LABELLED_LEADERS // 2, x).index)
        labelled = frame.assign(label=[frame.at[index, names] if index in leaders else "" for index in frame.index])
    text = "label" if "label" in labelled.columns else None
    figure = px.scatter(labelled, x=x, y=y, color=color, text=text, hover_name=names, color_discrete_sequence=SERIES[:3])
    figure.update_traces(marker=dict(size=9, line=dict(color=SURFACE, width=1)), textposition="top center",
                         textfont=dict(size=10, color=TEXT_SECONDARY))  # fmt: skip
    return figure


def _histogram(frame, x, y, color):
    figure = px.histogram(frame, x=x, color=color, color_discrete_sequence=SERIES, nbins=30)
    figure.update_layout(bargap=0.06)
    return figure


def _treemap(frame, x, y, color):
    figure = px.treemap(frame, path=[x], values=y, color=y, color_continuous_scale=SEQUENTIAL)
    figure.update_layout(coloraxis_showscale=False)
    return figure


def _styled(figure: go.Figure, legend: bool) -> go.Figure:
    axis = dict(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=TEXT_SECONDARY), title_font=dict(color=TEXT_SECONDARY))
    figure.update_layout(
        height=CHART_HEIGHT, margin=MARGIN, plot_bgcolor=SURFACE, paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=TEXT_PRIMARY, size=12), showlegend=legend,
        legend=dict(orientation="h", y=-0.18, title=None), hoverlabel=dict(bgcolor="white", font_size=12),
    )  # fmt: skip
    figure.update_xaxes(**axis)
    figure.update_yaxes(**axis)
    return figure


def _fold_other(frame: pd.DataFrame, names: str, values: str) -> pd.DataFrame:
    if len(frame) <= MAX_CATEGORIES:
        return frame
    ordered = frame.sort_values(values, ascending=False)
    head, tail = ordered.iloc[: MAX_CATEGORIES - 1], ordered.iloc[MAX_CATEGORIES - 1 :]
    return pd.concat([head[[names, values]], pd.DataFrame({names: ["Other"], values: [tail[values].sum()]})])


def _first_numeric(frame: pd.DataFrame, exclude: str) -> str | None:
    numeric = [column for column in frame.select_dtypes("number").columns if column != exclude]
    return numeric[0] if numeric else None
