from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .features import FEATURE_LABELS
from .ranking import FACTORS

FACTOR_PALETTE = ["#1f4e79", "#2e86ab", "#57b8a5", "#a5d6a7", "#f2c14e", "#f08a4b", "#c8553d"]
POSITIVE_COLOR, NEGATIVE_COLOR = "#1f7a5a", "#c0504d"
TIGHT_MARGIN = dict(l=10, r=10, t=40, b=10)
SQL_CHARTS = {"bar": px.bar, "line": px.line, "scatter": px.scatter, "pie": px.pie, "histogram": px.histogram}
MIN_DRIVER_WEIGHT = 0.05


def factor_points_chart(picks: list[dict]) -> dict:
    figure = go.Figure()
    labels = [f"#{pick['rank']} {pick['where'][:28]}" for pick in picks]
    for (label, _), color in zip(FACTORS.values(), FACTOR_PALETTE):
        figure.add_bar(name=label, marker_color=color, y=labels, x=[pick["points"][label] for pick in picks], orientation="h")
    figure.update_layout(
        barmode="stack",
        title="Why each pick scores (points per factor)",
        height=320,
        yaxis=dict(autorange="reversed"),
        legend=dict(orientation="h", y=-0.25),
        margin=TIGHT_MARGIN,
    )
    return figure.to_dict()


def criteria_points_chart(picks: list[dict], title: str) -> dict:
    """Stacked points per criterion for each site (any use case: the criteria come from the picks)."""
    figure = go.Figure()
    labels = [f"#{pick['rank']} {pick['where'][:32]}" for pick in picks]
    criteria = list(picks[0]["points"]) if picks else []
    for index, criterion in enumerate(criteria):
        color = FACTOR_PALETTE[index % len(FACTOR_PALETTE)]
        figure.add_bar(name=criterion, marker_color=color, y=labels, x=[pick["points"][criterion] for pick in picks], orientation="h")
    figure.update_layout(
        barmode="stack",
        title=title,
        height=320,
        yaxis=dict(autorange="reversed"),
        legend=dict(orientation="h", y=-0.25),
        margin=TIGHT_MARGIN,
    )
    return figure.to_dict()


def pattern_chart(describes: str, coefficients: pd.Series) -> dict:
    drivers = coefficients[coefficients.abs() > MIN_DRIVER_WEIGHT]
    colors = [NEGATIVE_COLOR if value < 0 else POSITIVE_COLOR for value in drivers.values]
    figure = go.Figure(go.Bar(x=drivers.values, y=list(drivers.index), orientation="h", marker_color=colors))
    figure.update_layout(title=f"Where {describes} already are (standardised drivers)", height=420, margin=TIGHT_MARGIN)
    return figure.to_dict()


def brand_dna_chart(brand: str, coefficients: pd.Series) -> dict:
    drivers = coefficients[coefficients.abs() > MIN_DRIVER_WEIGHT]
    bar = go.Bar(
        x=drivers.values,
        y=[FEATURE_LABELS[name] for name in drivers.index],
        orientation="h",
        marker_color=[NEGATIVE_COLOR if value < 0 else POSITIVE_COLOR for value in drivers.values],
    )
    figure = go.Figure(bar)
    figure.update_layout(title=f"{brand} location DNA (standardised drivers)", height=420, margin=TIGHT_MARGIN)
    return figure.to_dict()


def sql_chart(frame: pd.DataFrame, kind: str, x: str, y: str | None, color: str | None, title: str | None) -> dict:
    plot = SQL_CHARTS[kind]
    if kind == "pie":
        figure = plot(frame, names=x, values=y, title=title)
    elif kind == "histogram":
        figure = plot(frame, x=x, color=color, title=title)
    else:
        figure = plot(frame, x=x, y=y, color=color, title=title)
    figure.update_layout(height=380, margin=TIGHT_MARGIN)
    return figure.to_dict()
