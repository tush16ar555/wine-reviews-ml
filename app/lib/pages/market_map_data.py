"""Data prep for the Market Map page (marketing / category managers).

Pure pandas: every function takes the (already filtered) wines frame and returns
a small aggregate, so it can be unit-tested without Streamlit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Myth card pair: the famous grape vs the overlooked one.
MYTH_UNDERDOG = "Portuguese Red"
MYTH_FAMOUS = "Cabernet Sauvignon"

VINTAGE_MIN, VINTAGE_MAX = 1995, 2016  # outside this range there are too few reviews per year


def variety_stats(df: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Priced reviews, average points and median price for the named varieties.

    Uses priced reviews only so "X points at $Y" compares the same wines.
    """
    sub = df[df["variety"].isin(names) & df["price"].notna()]
    out = sub.groupby("variety").agg(
        reviews=("points", "size"),
        avg_points=("points", "mean"),
        median_price=("price", "median"),
    )
    return out.reindex(names)


def variety_bubbles(df: pd.DataFrame, min_reviews: int = 100) -> pd.DataFrame:
    """One row per variety: volume, median price, average points and value gap.

    value_gap = average points minus the points expected at that median price,
    from a straight-line fit of points on log median price across varieties.
    Positive gap = scores above what its price tier predicts (under-priced).
    """
    g = df.dropna(subset=["price"]).groupby("variety").agg(
        reviews=("points", "size"),
        avg_points=("points", "mean"),
        median_price=("price", "median"),
        countries=("country", "nunique"),
    )
    g = g[g["reviews"] >= min_reviews].reset_index()
    if len(g) >= 3:
        x = np.log(g["median_price"])
        slope, intercept = np.polyfit(x, g["avg_points"], 1, w=np.sqrt(g["reviews"]))
        g["expected_points"] = intercept + slope * x
        g["value_gap"] = g["avg_points"] - g["expected_points"]
    else:
        g["expected_points"] = np.nan
        g["value_gap"] = 0.0
    return g.sort_values("reviews", ascending=False)


def vintage_lines(
    df: pd.DataFrame, countries: list[str], min_reviews: int = 30
) -> pd.DataFrame:
    """Average points per vintage per country, with the 25th-75th percentile band."""
    sub = df[
        df["country"].isin(countries)
        & df["vintage"].between(VINTAGE_MIN, VINTAGE_MAX)
    ]
    g = sub.groupby(["country", "vintage"]).agg(
        reviews=("points", "size"),
        avg_points=("points", "mean"),
        p25=("points", lambda s: s.quantile(0.25)),
        p75=("points", lambda s: s.quantile(0.75)),
    ).reset_index()
    g = g[g["reviews"] >= min_reviews]
    g["vintage"] = g["vintage"].astype(int)
    return g


def best_vintages(lines: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Top N vintages per country by average points (for the 'years to promote' note)."""
    return (
        lines.sort_values("avg_points", ascending=False)
        .groupby("country")
        .head(n)
        .sort_values(["country", "avg_points"], ascending=[True, False])
    )


def top_wineries(df: pd.DataFrame, n: int = 15, min_reviews: int = 3) -> pd.DataFrame:
    """Wineries ranked by average points (ties broken by reviews), with value columns."""
    g = df.groupby("winery").agg(
        reviews=("points", "size"),
        avg_points=("points", "mean"),
        median_price=("price", "median"),
        best=("points", "max"),
    )
    g = g[g["reviews"] >= min_reviews]
    return (
        g.sort_values(["avg_points", "reviews"], ascending=[False, False])
        .head(n)
        .reset_index()
    )


def winery_profile(df: pd.DataFrame, winery: str) -> dict:
    """Headline numbers and wine list for one winery (within the current scope)."""
    w = df[df["winery"] == winery]
    return {
        "reviews": len(w),
        "avg_points": w["points"].mean(),
        "median_price": w["price"].median(),
        "varieties": w["variety"].value_counts().head(5),
        "provinces": w["province"].dropna().unique().tolist(),
        "wines": w.sort_values(["points", "price"], ascending=[False, True])[
            ["wine_id", "title", "variety", "vintage", "points", "price", "taster_name"]
        ],
    }
