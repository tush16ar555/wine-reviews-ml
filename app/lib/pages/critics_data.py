"""Data prep for the Critics' Desk page (taster comparisons).

Everything here is pure pandas so it can be tested without Streamlit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

UNKNOWN = "Unknown"
MIN_REVIEWS = 100      # critics with fewer reviews are shown greyed / left out of rankings
MIN_CELL = 30          # minimum reviews for a critic x country heatmap cell
SHRINK_K = 50          # shrinkage for the critic lean (reviews worth of "no lean")


def named(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with a named critic."""
    return df[df["taster_name"].notna() & (df["taster_name"] != UNKNOWN)]


def critic_lean(full: pd.DataFrame) -> pd.Series:
    """How many points each critic sits above or below the average for the
    same country and variety, shrunk toward 0 for critics with few reviews.

    Computed on the full table so a critic's lean does not change with filters.
    """
    n = named(full)
    cv_mean = n.groupby(["country", "variety"])["points"].transform("mean")
    resid = (n["points"] - cv_mean).rename("resid")
    g = pd.concat([n["taster_name"], resid], axis=1).groupby("taster_name")["resid"]
    lean = g.sum() / (g.count() + SHRINK_K)
    # centre so the average named review is unchanged (adjustment moves no total)
    lean = lean - np.average(lean, weights=g.count())
    lean[UNKNOWN] = 0.0  # unattributed reviews are left as they are
    return lean.rename("lean")


def add_adjusted(df: pd.DataFrame, lean: pd.Series) -> pd.DataFrame:
    out = df.copy()
    out["lean"] = out["taster_name"].map(lean).fillna(0.0).astype(float)
    out["adj_points"] = out["points"] - out["lean"]
    return out


def critic_summary(df: pd.DataFrame, lean: pd.Series | None = None) -> pd.DataFrame:
    """One row per named critic: volume, mean, 89/90 counts and jump ratio."""
    n = named(df)
    if n.empty:
        return pd.DataFrame(columns=["critic", "reviews", "avg_points", "n89", "n90",
                                     "ratio_90_89", "countries", "lean"])
    g = n.groupby("taster_name")
    s = pd.DataFrame({
        "reviews": g.size(),
        "avg_points": g["points"].mean(),
        "n89": g["points"].apply(lambda p: int((p == 89).sum())),
        "n90": g["points"].apply(lambda p: int((p == 90).sum())),
        "countries": g["country"].nunique(),
        "median_words": g["desc_len"].median(),
    })
    s["ratio_90_89"] = np.where(s["n89"] > 0, s["n90"] / s["n89"].replace(0, np.nan), np.nan)
    if lean is not None:
        s["lean"] = lean.reindex(s.index).fillna(0.0)
    s = s.reset_index().rename(columns={"taster_name": "critic"})
    return s.sort_values("reviews", ascending=False, ignore_index=True)


def score_distribution(df: pd.DataFrame, critic: str | None) -> pd.DataFrame:
    """Share of reviews at each score, for one critic (or everyone if None)."""
    sub = df if critic is None else df[df["taster_name"] == critic]
    counts = sub["points"].value_counts().reindex(range(80, 101), fill_value=0)
    out = counts.rename_axis("points").reset_index(name="reviews")
    total = out["reviews"].sum()
    out["share"] = out["reviews"] / total if total else 0.0
    return out


def critic_country_grid(df: pd.DataFrame, min_cell: int = MIN_CELL) -> pd.DataFrame:
    """Average points per critic x country, with cell size; small cells dropped."""
    n = named(df)
    g = n.groupby(["taster_name", "country"])["points"].agg(avg_points="mean", reviews="size")
    g = g[g["reviews"] >= min_cell].reset_index().rename(columns={"taster_name": "critic"})
    # each cell compared with all critics in that country
    country_avg = n.groupby("country")["points"].mean()
    g["vs_country"] = g["avg_points"] - g["country"].map(country_avg)
    return g


def country_spread(grid: pd.DataFrame, min_critics: int = 2) -> pd.DataFrame:
    """Countries where several critics overlap, with the gap between their averages."""
    if grid.empty:
        return pd.DataFrame(columns=["country", "critics", "low", "high", "gap"])
    g = grid.groupby("country")["avg_points"].agg(critics="size", low="min", high="max")
    g["gap"] = g["high"] - g["low"]
    return g[g["critics"] >= min_critics].sort_values("gap", ascending=False).reset_index()


def words_by_points(df: pd.DataFrame, critics: list[str]) -> pd.DataFrame:
    """Median review length at each score for the given critics."""
    sub = df[df["taster_name"].isin(critics)]
    g = sub.groupby(["taster_name", "points"])["desc_len"].agg(median_words="median", reviews="size")
    g = g[g["reviews"] >= 10].reset_index().rename(columns={"taster_name": "critic"})
    return g


def words_per_point(df: pd.DataFrame, min_reviews: int = MIN_REVIEWS) -> pd.DataFrame:
    """Slope of review length on points per critic: extra words per extra point."""
    rows = []
    for critic, g in named(df).groupby("taster_name"):
        if len(g) < min_reviews or g["points"].nunique() < 3:
            continue
        slope, _ = np.polyfit(g["points"].to_numpy(float), g["desc_len"].to_numpy(float), 1)
        r = np.corrcoef(g["points"], g["desc_len"])[0, 1]
        rows.append({"critic": critic, "words_per_point": slope, "r": r, "reviews": len(g)})
    out = pd.DataFrame(rows, columns=["critic", "words_per_point", "r", "reviews"])
    return out.sort_values("words_per_point", ascending=False, ignore_index=True)


def critic_countries(df: pd.DataFrame, critic: str) -> pd.DataFrame:
    sub = df[df["taster_name"] == critic]
    g = sub.groupby("country")["points"].agg(reviews="size", avg_points="mean")
    return g.sort_values("reviews", ascending=False).reset_index()


def extremes(df: pd.DataFrame, critic: str, country: str | None, n: int = 5):
    sub = df[df["taster_name"] == critic]
    if country:
        sub = sub[sub["country"] == country]
    cols = ["wine_id", "title", "country", "variety", "points", "price", "description"]
    hi = sub.sort_values(["points", "price"], ascending=[False, True]).head(n)[cols]
    lo = sub.sort_values(["points", "price"], ascending=[True, False]).head(n)[cols]
    return hi, lo


def top_n_shift(df_adj: pd.DataFrame, n: int = 100) -> dict:
    """Compare the top n by raw points with the top n by critic-adjusted points.

    Raw ties at the cut-off are all counted as "in" the raw top n, so the
    count of newcomers is not an artefact of tie-breaking.
    """
    if len(df_adj) == 0:
        return {"n": 0, "newcomers": 0, "raw_cut": None, "raw_pool": 0}
    n = min(n, len(df_adj))
    raw_cut = df_adj["points"].nlargest(n).min()
    raw_pool = set(df_adj.loc[df_adj["points"] >= raw_cut, "wine_id"])
    adj_top = df_adj.sort_values(["adj_points", "points"], ascending=False).head(n)
    newcomers = int((~adj_top["wine_id"].isin(raw_pool)).sum())
    return {"n": n, "newcomers": newcomers, "raw_cut": int(raw_cut), "raw_pool": len(raw_pool),
            "adj_top": adj_top}


def myth_numbers(full: pd.DataFrame) -> dict:
    """Numbers for the myth-vs-data card, from the full (unfiltered) table."""
    n = named(full)
    fr = n[n["country"] == "France"].groupby("taster_name")["points"].agg(["mean", "size"])
    fr = fr[fr["size"] >= MIN_REVIEWS]
    vc = full["points"].value_counts()
    vb = n[n["taster_name"] == "Virginie Boone"]["points"].value_counts()
    return {
        "france_low": float(fr["mean"].min()), "france_high": float(fr["mean"].max()),
        "france_low_critic": fr["mean"].idxmin(), "france_high_critic": fr["mean"].idxmax(),
        "n90": int(vc.get(90, 0)), "n89": int(vc.get(89, 0)),
        "boone_ratio": float(vb.get(90, 0) / max(vb.get(89, 1), 1)),
    }
