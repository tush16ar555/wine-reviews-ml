"""Data prep for the Value Finder page (buyers, retail, sommeliers).

Pure pandas/numpy, no Streamlit, so it can be tested on its own.

Fair price: the saved price model (LightGBM on note + metadata, predicts log1p price)
scored once for every priced wine and stored in models/fair_price.parquet, because
scoring 111k notes takes ~12 s, too slow for a page load. Rebuild with:

    python -m app.lib.pages.value_finder_data          # from the repo root

80% of priced wines were in the model's training set, so their fair price leans
toward the real price (median error 12% in-sample vs 18% held out). The file keeps
a `held_out` flag (the notebook's 80/20 split, seed 42) so the page can say which
bargains the model never saw.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FAIR_FILE = ROOT / "models" / "fair_price.parquet"
SEED = 42
CAT_COLS = ["country", "province", "variety", "taster_name", "region_1", "winery"]

# Myth card, checked against the data in tests (verified 2026-12-13).
MYTH = "Great wine is expensive"
FACT = "1,598 wines score 92+ at $25 or less"
BARGAIN_POINTS, BARGAIN_PRICE = 92, 25


# ---------------------------------------------------------------------------
# Fair price (offline build)
# ---------------------------------------------------------------------------
def build_fair_prices(wines: pd.DataFrame, model) -> pd.DataFrame:
    """wine_id, fair_price, held_out for every wine with a price.

    Mirrors 03_price_model.ipynb: categorical gaps -> 'Unknown', same 80/20 split."""
    from sklearn.model_selection import train_test_split

    X = wines.copy()
    for c in CAT_COLS:
        X[c] = X[c].astype(object).where(X[c].notna(), "Unknown")
    priced = X[X["price"].notna()]
    _, test = train_test_split(priced, test_size=0.2, random_state=SEED)
    return pd.DataFrame({
        "wine_id": priced["wine_id"].to_numpy(),
        "fair_price": np.expm1(model.predict(priced)).round(2),
        "held_out": priced.index.isin(test.index),
    })


def attach_fair(df: pd.DataFrame, fair: pd.DataFrame) -> pd.DataFrame:
    """Add fair_price, held_out and value_ratio (fair / actual; >1 = cheaper than the model expects)."""
    out = df.merge(fair, on="wine_id", how="left")
    out["held_out"] = out["held_out"].astype("boolean").fillna(False).astype(bool)
    out["value_ratio"] = out["fair_price"] / out["price"]
    return out


# ---------------------------------------------------------------------------
# Charts and tables
# ---------------------------------------------------------------------------
def count_bargains(df: pd.DataFrame, min_points: int = BARGAIN_POINTS, budget: float = BARGAIN_PRICE) -> int:
    return int(((df["points"] >= min_points) & (df["price"] <= budget)).sum())


def in_sweet_spot(df: pd.DataFrame, budget: float, min_points: int) -> pd.Series:
    return (df["points"] >= min_points) & (df["price"] <= budget)


def scatter_frame(df: pd.DataFrame, budget: float, min_points: int, n: int = 12000,
                  seed: int = 0) -> pd.DataFrame:
    """Priced wines for the price-vs-points scatter: every sweet-spot wine plus a random
    sample of the rest (120k dots is too heavy for the browser). Adds jittered points
    so the integer scores don't stack into lines, and a `zone` label."""
    p = df[df["price"].notna()]
    hit = in_sweet_spot(p, budget, min_points)
    rest = p[~hit]
    if len(rest) > n:
        rest = rest.sample(n, random_state=seed)
    out = pd.concat([p[hit], rest])
    rng = np.random.default_rng(seed)
    out = out.assign(points_jit=out["points"] + rng.uniform(-0.35, 0.35, len(out)),
                     zone=np.where(in_sweet_spot(out, budget, min_points), "Sweet spot", "Other wines"))
    return out


def price_curve(df: pd.DataFrame, min_n: int = 5) -> pd.DataFrame:
    """Median, 25th and 75th percentile price per score, and the cost of each extra point."""
    g = df.dropna(subset=["price"]).groupby("points")["price"]
    out = pd.DataFrame({"n": g.size(), "median_price": g.median(),
                        "p25": g.quantile(0.25), "p75": g.quantile(0.75)}).reset_index()
    out = out[out["n"] >= min_n].reset_index(drop=True)
    out["step_pct"] = out["median_price"].pct_change() * 100   # % more per extra point
    return out


def value_ranking(df: pd.DataFrame, by: str, budget: float, min_points: int,
                  min_n: int = 30, top: int = 15) -> pd.DataFrame:
    """Groups ranked by median points per dollar, with the number of sweet-spot wines in each."""
    p = df[df["price"].notna() & df[by].notna()]
    if p.empty:
        return pd.DataFrame(columns=[by, "n", "avg_points", "median_price", "ppd", "sweet_spot"])
    p = p.assign(_hit=in_sweet_spot(p, budget, min_points))
    g = p.groupby(by, observed=True).agg(
        n=("points", "size"), avg_points=("points", "mean"),
        median_price=("price", "median"), ppd=("points_per_dollar", "median"),
        sweet_spot=("_hit", "sum"))
    g = g[g["n"] >= min_n].reset_index()
    g["avg_points"] = g["avg_points"].round(2)
    g["ppd"] = g["ppd"].round(2)
    g["sweet_spot"] = g["sweet_spot"].astype(int)
    return g.sort_values("ppd", ascending=False).head(top).reset_index(drop=True)


def bargain_table(df: pd.DataFrame, budget: float, min_points: int, n: int = 50,
                  sort: str = "value_ratio") -> pd.DataFrame:
    """Sweet-spot wines, best first. sort: 'value_ratio' (model's fair price / price),
    'points_per_dollar' or 'points'."""
    cols = ["wine_id", "title", "variety", "country", "province", "points", "price",
            "fair_price", "value_ratio", "held_out", "points_per_dollar"]
    s = df[in_sweet_spot(df, budget, min_points)]
    tie = "points" if sort != "points" else "points_per_dollar"
    s = s.sort_values([sort, tie], ascending=False, na_position="last")
    return s[[c for c in cols if c in s]].head(n).reset_index(drop=True)


def next_level(drill: dict) -> str | None:
    """Which column the drill bars group by at the current level (None = show wines).
    Walks country > province > variety, skipping levels already set (a grape picked on another
    page still gets ranked by country, then region)."""
    if drill.get("winery"):
        return None
    for level in ("country", "province", "variety"):
        if not drill.get(level):
            return level
    return None


def main() -> None:
    import joblib
    wines = pd.read_parquet(ROOT / "data" / "processed" / "wines.parquet")
    model = joblib.load(ROOT / "models" / "price_model.joblib")
    fair = build_fair_prices(wines, model)
    fair.to_parquet(FAIR_FILE, index=False)
    err = attach_fair(wines, fair).dropna(subset=["fair_price"])
    ape = (err["fair_price"] - err["price"]).abs() / err["price"]
    print(f"{len(fair):,} fair prices -> {FAIR_FILE}")
    print(f"median abs % error: held out {ape[err['held_out']].median():.3f}, "
          f"training rows {ape[~err['held_out']].median():.3f}")


if __name__ == "__main__":
    sys.exit(main())
