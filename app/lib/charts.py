"""Shared click-to-drill charts.

click_treemap: a treemap whose boxes are clickable. Plotly's own go.Treemap never sends a
selection to Streamlit (it zooms natively), so this lays boxes out with the squarified
algorithm and draws each one as a bar with its own width and base. Bars do report clicks,
so `ui.plot_click` returns the clicked box's label in customdata[0].
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import theme


def _worst(row: list[float], w: float) -> float:
    s = sum(row)
    return max(max(w * w * r / (s * s), (s * s) / (w * w * r)) for r in row)


def squarify(values: list[float], x: float, y: float, w: float, h: float) -> list[tuple]:
    """Squarified treemap layout (Bruls, Huizing, van Wijk 2000). values sorted descending,
    already scaled so sum(values) == w * h. Returns (x, y, w, h) per value, in input order."""
    rects: list[tuple] = []
    vals = list(values)
    while vals:
        short = min(w, h)
        row = [vals.pop(0)]
        while vals and _worst(row + [vals[0]], short) <= _worst(row, short):
            row.append(vals.pop(0))
        s = sum(row)
        if w >= h:                      # lay the row as a column on the left
            cw = s / h
            yy = y
            for r in row:
                rects.append((x, yy, cw, r / cw))
                yy += r / cw
            x, w = x + cw, w - cw
        else:                           # lay the row along the top
            rh = s / w
            xx = x
            for r in row:
                rects.append((xx, y, r / rh, rh))
                xx += r / rh
            y, h = y + rh, h - rh
    return rects


def click_treemap(df: pd.DataFrame, label: str, size: str = "reviews", color: str = "avg_points",
                  height: int = 520, max_boxes: int = 30, selected: str | None = None,
                  color_title: str = "Avg points", hover_extra: dict | None = None) -> go.Figure:
    """Clickable one-level treemap: one box per row of df (largest max_boxes), area = size,
    colour = color on the shared sequential scale. customdata[0] is the label.
    hover_extra: {column: format} added to the hover, e.g. {"median_price": "$%.0f"}."""
    d = df[df[size] > 0].sort_values(size, ascending=False).head(max_boxes).reset_index(drop=True)
    fig = go.Figure()
    if d.empty:
        return fig
    W, H = 100.0, 60.0
    vals = (d[size] / d[size].sum() * W * H).tolist()
    rects = squarify(vals, 0, 0, W, H)
    d["x0"], d["y0"], d["w"], d["h"] = zip(*rects)
    lo, hi = float(d[color].min()), float(d[color].max())
    if hi - lo < 0.5:
        lo, hi = lo - 0.25, hi + 0.25
    share = d[size] / d[size].sum()
    # label only boxes big enough to hold text; size text by box width
    def fit(lab: str, w: float) -> str:      # ~1.2 characters per layout unit at a typical width
        n = max(int(w * 1.2), 1)
        return lab if len(lab) <= n else lab[: max(n - 1, 1)] + "…"
    text = [f"<b>{fit(str(lab), w)}</b><br>{c:.1f}" if (w > 9 and h > 6)
            else (fit(str(lab), w) if w > 5 and h > 3 else "")
            for lab, c, w, h in zip(d[label], d[color], d["w"], d["h"])]
    extra_cols = list((hover_extra or {}).keys())
    hover = (f"<b>%{{customdata[0]}}</b><br>{size.replace('_', ' ')}: %{{customdata[1]:,}}"
             f" (%{{customdata[2]:.0%}})<br>{color_title}: %{{customdata[3]:.2f}}")
    for i, (c, fmt) in enumerate((hover_extra or {}).items()):
        hover += f"<br>{c.replace('_', ' ')}: %{{customdata[{4 + i}]:{fmt}}}"
    custom = np.column_stack([d[label].astype(object), d[size].astype(object), share.astype(object),
                              d[color].astype(object)] + [d[c].astype(object) for c in extra_cols]).tolist()
    line_col = [theme.GOLD if (selected is not None and lab == selected) else "white" for lab in d[label]]
    fig.add_trace(go.Bar(
        x=d["x0"] + d["w"] / 2, y=d["h"], base=d["y0"], width=d["w"], orientation="v",
        marker=dict(color=d[color], colorscale=theme.SEQUENTIAL, cmin=lo, cmax=hi,
                    line=dict(color=line_col, width=[4 if c == theme.GOLD else 2 for c in line_col]),
                    colorbar=dict(title=color_title, thickness=12, len=0.7)),
        text=text, textposition="inside", insidetextanchor="middle", textangle=0,
        textfont=dict(color=["white" if (c - lo) / (hi - lo) > 0.45 else theme.INK for c in d[color]],
                      size=12), constraintext="none",
        customdata=custom, hovertemplate=hover + "<extra></extra>",
    ))
    fig.update_layout(height=height, bargap=0, showlegend=False, margin=dict(l=4, r=4, t=4, b=4),
                      xaxis=dict(range=[0, W], visible=False, fixedrange=True),
                      yaxis=dict(range=[H, 0], visible=False, fixedrange=True),
                      uniformtext=dict(minsize=9, mode="hide"), dragmode=False)
    return fig
