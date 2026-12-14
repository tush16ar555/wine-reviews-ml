"""Plotly figures for the Market Map page.

Colours come from the shared theme (app/lib/theme.py): sequential for points,
diverging for "above/below its price tier", categorical for country lines.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from lib import theme

SEQUENTIAL = theme.SEQUENTIAL      # low -> high points
DIVERGING = theme.DIVERGING        # below -> above its price tier
CATEGORICAL = theme.CATEGORICAL
TEXT_2 = theme.MUTED
GRID = theme.GRID


def _cd(*cols) -> np.ndarray:
    """customdata as an object array so numbers stay numbers next to strings."""
    return np.column_stack([np.asarray(c, dtype=object) for c in cols])


def _base(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=8, b=8),
        font=dict(size=13),
        hoverlabel=dict(font_size=13),
    )
    return fig


def variety_bubbles(vb: pd.DataFrame, highlight: list[str] | None = None,
                    selected: str | None = None, height: int = 520) -> go.Figure:
    """Median price (log x) vs average points, size = reviews, colour = value gap."""
    highlight = set(highlight or [])
    if selected:
        highlight.add(selected)
    span = float(np.nanmax(np.abs(vb["value_gap"]))) if len(vb) else 1.0
    size = np.sqrt(vb["reviews"])
    fig = go.Figure()
    # expected-points line: where a variety "should" sit for its price
    if vb["expected_points"].notna().any():
        line = vb.sort_values("median_price")
        fig.add_trace(go.Scatter(
            x=line["median_price"], y=line["expected_points"], mode="lines",
            line=dict(color=TEXT_2, width=1.5, dash="dot"), hoverinfo="skip",
            name="Points expected at that price", showlegend=True,
        ))
    fig.add_trace(go.Scatter(
        x=vb["median_price"], y=vb["avg_points"], mode="markers+text",
        text=[v if v in highlight else "" for v in vb["variety"]],
        textposition="top center", textfont=dict(size=12),
        customdata=_cd(vb["variety"], vb["reviews"], vb["value_gap"]),
        marker=dict(
            size=size, sizemode="area", sizeref=2.0 * size.max() / 55**2, sizemin=6,
            color=vb["value_gap"], colorscale=DIVERGING, cmin=-span, cmax=span,
            colorbar=dict(title="Points vs<br>price tier", thickness=12, len=0.6),
            line=dict(width=[3 if v == selected else 1.5 for v in vb["variety"]],
                      color=[theme.INK if v == selected else "white" for v in vb["variety"]]),
            opacity=0.9,
        ),
        hovertemplate="<b>%{customdata[0]}</b><br>Median $%{x:.0f} · avg %{y:.2f} pts"
                      "<br>%{customdata[1]:,} reviews"
                      "<br>%{customdata[2]:+.2f} pts vs its price tier<extra></extra>",
        name="Variety", showlegend=False,
    ))
    fig.update_xaxes(type="log", title="Median price (USD, log scale)", tickprefix="$",
                     gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title="Average points", gridcolor=GRID, zeroline=False)
    fig.update_layout(legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"),
                      clickmode="event+select", dragmode="pan")
    return _base(fig, height)


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def vintage_lines(vl: pd.DataFrame, countries: list[str], height: int = 420) -> go.Figure:
    """Average points by vintage per country, with a 25th-75th percentile band."""
    fig = go.Figure()
    for i, c in enumerate(countries):
        d = vl[vl["country"] == c].sort_values("vintage")
        if d.empty:
            continue
        col = CATEGORICAL[i % len(CATEGORICAL)]
        fig.add_trace(go.Scatter(
            x=pd.concat([d["vintage"], d["vintage"][::-1]]),
            y=pd.concat([d["p75"], d["p25"][::-1]]),
            fill="toself", fillcolor=_rgba(col, 0.12), line=dict(width=0),
            hoverinfo="skip", showlegend=False, legendgroup=c,
        ))
        fig.add_trace(go.Scatter(
            x=d["vintage"], y=d["avg_points"], mode="lines+markers", name=c,
            legendgroup=c, line=dict(color=col, width=2), marker=dict(size=7),
            customdata=_cd(d["reviews"], d["p25"], d["p75"]),
            hovertemplate=f"<b>{c}</b> %{{x}}<br>Average %{{y:.2f}} pts"
                          "<br>Middle half %{customdata[1]:.0f}-%{customdata[2]:.0f}"
                          "<br>%{customdata[0]:,} reviews<extra></extra>",
        ))
    fig.update_xaxes(title="Vintage", dtick=2, gridcolor=GRID)
    fig.update_yaxes(title="Points", gridcolor=GRID)
    fig.update_layout(hovermode="x unified",
                      legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"))
    return _base(fig, height)


def winery_bars(tw: pd.DataFrame, selected: str | None = None, height: int = 460) -> go.Figure:
    """Top wineries by average points; click a bar to open the winery profile."""
    d = tw.iloc[::-1]
    colors = [theme.GOLD if w == selected else theme.WINE for w in d["winery"]]
    fig = go.Figure(go.Bar(
        x=d["avg_points"], y=d["winery"], orientation="h",
        marker=dict(color=colors, cornerradius=4),
        customdata=_cd(d["winery"], d["reviews"], d["median_price"].fillna(0)),
        text=[f"{p:.1f}" for p in d["avg_points"]], textposition="outside",
        hovertemplate="<b>%{y}</b><br>Average %{x:.2f} pts<br>%{customdata[1]} reviews"
                      "<br>Median $%{customdata[2]:.0f}<extra></extra>",
    ))
    lo = max(80, float(d["avg_points"].min()) - 2) if len(d) else 80
    fig.update_xaxes(range=[lo, 100], title="Average points", gridcolor=GRID)
    fig.update_yaxes(title=None, automargin=True)
    fig.update_layout(clickmode="event+select", bargap=0.25)
    _base(fig, height)
    fig.update_layout(margin=dict(t=40))  # keep the top bar clear of the modebar
    return fig
