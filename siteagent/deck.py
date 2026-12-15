"""Turns renderer-agnostic map layer specs (see map_layers.py) into pydeck layers and a fitted view."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pydeck as pdk

VIRIDIS_STOPS = [(253, 231, 37), (94, 201, 98), (33, 145, 140), (59, 82, 139), (68, 1, 84)]
GATED_FILL = [150, 150, 150, 70]
WHITE = [255, 255, 255]
PICK_FILL = [17, 24, 39, 240]
CIRCLE_FILL, CIRCLE_LINE = [30, 120, 220, 25], [30, 120, 220, 200]
FOCUS_TYPES = ("picks", "polygons", "circle")
MIN_ZOOM, MAX_ZOOM = 9, 16.5
MAX_POINTS_FOR_VIEW = 3000


def to_deck_layers(layers: list[dict]) -> list[pdk.Layer]:
    deck_layers = []
    for layer in layers:
        if layer.get("data"):
            deck_layers += BUILDERS[layer["type"]](layer)
    return deck_layers


def fit_view(layers: list[dict], fallback: dict) -> dict:
    focus = [layer for layer in layers if layer["type"] in FOCUS_TYPES] or layers
    points = [point for layer in focus for point in _layer_points(layer)]
    if not points:
        return fallback
    coordinates = np.array(points)
    lat, lon = coordinates[:, 0], coordinates[:, 1]
    span = max(lat.max() - lat.min(), (lon.max() - lon.min()) * 0.9, 0.004)
    zoom = float(np.clip(np.log2(360 / span) - 0.7, MIN_ZOOM, MAX_ZOOM))
    return dict(lat=float(np.median(lat)), lon=float(np.median(lon)), zoom=zoom)


def color_scale(value: float, low: float, high: float) -> list[int]:
    position = 0 if high == low else (value - low) / (high - low)
    position = min(max(position, 0), 1) * (len(VIRIDIS_STOPS) - 1)
    index = int(min(position, len(VIRIDIS_STOPS) - 2))
    fraction = position - index
    start, end = VIRIDIS_STOPS[index], VIRIDIS_STOPS[index + 1]
    return [int(start[channel] + (end[channel] - start[channel]) * fraction) for channel in range(3)]


def _polygons(layer: dict) -> list[pdk.Layer]:
    return [
        pdk.Layer(
            "PolygonLayer",
            layer["data"],
            get_polygon="polygon",
            get_fill_color=layer.get("color"),
            get_line_color=layer.get("line"),
            line_width_min_pixels=1,
            stroked=True,
            pickable=False,
        )
    ]


def _hexagons(layer: dict) -> list[pdk.Layer]:
    frame = pd.DataFrame(layer["data"])
    value = layer.get("value", "score")
    gates = frame.get("gate", pd.Series([""] * len(frame)))
    eligible = frame[gates == ""]
    low, high = (eligible[value].quantile(0.05), eligible[value].max()) if len(eligible) else (0, 1)
    frame["fill"] = [GATED_FILL if gate else [*color_scale(score, low, high), 170] for score, gate in zip(frame[value], gates)]
    frame["tip"] = [
        _hex_tip(neighbourhood, score, gate) for neighbourhood, score, gate in zip(frame.get("neighbourhood", ""), frame[value], gates)
    ]
    return [
        pdk.Layer(
            "H3HexagonLayer", frame, get_hexagon="hex", get_fill_color="fill", extruded=False, pickable=True, stroked=False, opacity=0.75
        )
    ]


def _heat(layer: dict) -> list[pdk.Layer]:
    weight = layer.get("weight", "units")
    return [pdk.Layer("HeatmapLayer", layer["data"], get_position="[lon, lat]", get_weight=weight, radius_pixels=40, opacity=0.55)]


def _points(layer: dict) -> list[pdk.Layer]:
    frame = pd.DataFrame(layer["data"])
    frame["tip"] = frame.get("label", "")
    return [
        pdk.Layer(
            "ScatterplotLayer",
            frame,
            get_position="[lon, lat]",
            get_fill_color=layer.get("color"),
            get_radius=layer.get("radius", 25),
            radius_min_pixels=3,
            stroked=True,
            get_line_color=WHITE,
            line_width_min_pixels=1,
            pickable=True,
        )
    ]


def _circles(layer: dict) -> list[pdk.Layer]:
    return [
        pdk.Layer(
            "ScatterplotLayer",
            layer["data"],
            get_position="[lon, lat]",
            get_radius=layer.get("radius", 400),
            filled=True,
            get_fill_color=CIRCLE_FILL,
            stroked=True,
            get_line_color=CIRCLE_LINE,
            line_width_min_pixels=2,
        )
    ]


def _picks(layer: dict) -> list[pdk.Layer]:
    frame = pd.DataFrame(layer["data"])
    frame["tip"] = frame.get("label", "")
    frame["number"] = frame["rank"].astype(str)
    markers = pdk.Layer(
        "ScatterplotLayer",
        frame,
        get_position="[lon, lat]",
        get_fill_color=PICK_FILL,
        get_radius=34,
        radius_min_pixels=9,
        stroked=True,
        get_line_color=WHITE,
        line_width_min_pixels=2,
        pickable=True,
    )
    numbers = pdk.Layer(
        "TextLayer", frame, get_position="[lon, lat]", get_text="number", get_color=WHITE, get_size=13, get_alignment_baseline="'center'"
    )
    return [markers, numbers]


def _hex_tip(neighbourhood: str, score: float, gate: str) -> str:
    return f"{str(neighbourhood).title()} · score {score:.1f}" + (f" · gated: {gate}" if gate else "")


def _layer_points(layer: dict) -> list[tuple[float, float]]:
    points = []
    for item in layer.get("data", [])[:MAX_POINTS_FOR_VIEW]:
        if "lat" in item:
            points.append((item["lat"], item["lon"]))
        elif "polygon" in item:
            points += [(lat, lon) for lon, lat in item["polygon"]]
    return points


BUILDERS = {"polygons": _polygons, "h3": _hexagons, "heat": _heat, "points": _points, "circle": _circles, "picks": _picks}
