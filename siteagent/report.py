"""Shareable HTML site report built from a rank_sites result."""

from __future__ import annotations

import datetime as dt
import html
import json

import plotly.graph_objects as go

STYLE = """
body { font-family: system-ui, -apple-system, Segoe UI, sans-serif; max-width: 1050px; margin: 32px auto; color: #1f2937; padding: 0 16px; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
td, th { border-bottom: 1px solid #e5e7eb; padding: 8px; text-align: left; vertical-align: top; }
th { background: #f8fafc; }
.muted { color: #6b7280; }
"""
HEADERS = ["#", "Where", "Score", "DNA fit", "Net capture", "Cannibal.", "Stays top-k", "Conf.", "Local drivers"]
METHOD = (
    "Brand DNA learned from all of the brand's CDMX stores (leave-one-alcaldía-out validated). "
    "Huff gravity model with every competitor (λ=2, 1.2 km). Robustness = 400 Dirichlet draws around the weights."
)
SOURCES = "Data: INEGI DENUE 05/2026, INEGI Censo 2020 (block level), OpenStreetMap contributors."


def site_report_html(ranking: dict, chart: dict | None) -> str:
    title = f"{ranking['brand']} – site report, {ranking['area']}"
    summary = (
        f"Generated {dt.date.today()} by Atlas. {ranking['candidates']} candidates; {ranking['gated_out']} gated "
        f"({ranking['gate']}). Weights: {json.dumps(ranking['weights_used'])}"
    )
    header_row = "".join(f"<th>{name}</th>" for name in HEADERS)
    rows = "".join(_pick_row(pick) for pick in ranking["picks"])
    figure = go.Figure(chart).to_html(include_plotlyjs="cdn", full_html=False) if chart else ""
    not_measured = ", ".join(ranking["not_measured"])
    return (
        f'<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title><style>{STYLE}</style></head><body>'
        f"<h1>{html.escape(title)}</h1><p class='muted'>{html.escape(summary)}</p>"
        f"<table><tr>{header_row}</tr>{rows}</table>{figure}"
        f"<h3>Method</h3><p>{METHOD} Not measured: {html.escape(not_measured)}.</p>"
        f"<p class='muted'>{SOURCES}</p></body></html>"
    )


def _pick_row(pick: dict) -> str:
    drivers = "; ".join(f"{driver['feature']} {driver['direction']}" for driver in pick["drivers"])
    cells = [
        str(pick["rank"]),
        f"<b>{html.escape(pick['where'])}</b><br><small>{html.escape(pick['colonia'])} · {pick['lat']}, {pick['lon']}</small>",
        str(pick["score"]),
        f"p{pick['dna_fit_percentile']}",
        f"{pick['huff_captured'] - pick['huff_cannibalised']:,}",
        f"{int(pick['cannibalisation_ratio'] * 100)}%",
        f"{int(pick['p_stays_top_k'] * 100)}% {pick['robustness']}",
        pick["data_confidence"],
        f"<small>{html.escape(drivers)}</small>",
    ]
    return "<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>"
