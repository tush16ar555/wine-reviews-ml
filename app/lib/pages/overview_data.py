"""Data prep for the Overview page. Pure pandas, no Streamlit, so it is testable."""
from __future__ import annotations

import numpy as np
import pandas as pd

ISO3 = {
    "Argentina": "ARG", "Armenia": "ARM", "Australia": "AUS", "Austria": "AUT",
    "Bosnia and Herzegovina": "BIH", "Brazil": "BRA", "Bulgaria": "BGR", "Canada": "CAN",
    "Chile": "CHL", "China": "CHN", "Croatia": "HRV", "Cyprus": "CYP", "Czech Republic": "CZE",
    "Egypt": "EGY", "England": "GBR", "France": "FRA", "Georgia": "GEO", "Germany": "DEU",
    "Greece": "GRC", "Hungary": "HUN", "India": "IND", "Israel": "ISR", "Italy": "ITA",
    "Lebanon": "LBN", "Luxembourg": "LUX", "Macedonia": "MKD", "Mexico": "MEX", "Moldova": "MDA",
    "Morocco": "MAR", "New Zealand": "NZL", "Peru": "PER", "Portugal": "PRT", "Romania": "ROU",
    "Serbia": "SRB", "Slovakia": "SVK", "Slovenia": "SVN", "South Africa": "ZAF", "Spain": "ESP",
    "Switzerland": "CHE", "Turkey": "TUR", "US": "USA", "Ukraine": "UKR", "Uruguay": "URY",
}
ISO3_TO_COUNTRY = {v: k for k, v in ISO3.items()}

METRICS = {
    "Average points": ("pts", "Avg points", ".2f"),
    "Points per dollar": ("ppd", "Median points per $", ".2f"),
}

# The eight headline myths from the plan, each pointing at the page that proves it.
MYTHS = [
    ("Great wine costs a lot", "1,598 wines score 92+ at $25 or less.", "Value Finder"),
    ("Price is the best clue to quality",
     "Review word count predicts score almost as well (r = 0.52 vs 0.62 for log price).", "Data Lab"),
    ("A 100-point scale is continuous",
     "90 is awarded 25% more often than 89 (13,886 vs 11,130); for one critic, 4.1 times as often.",
     "Critics' Desk"),
    ("Expensive means better, steadily",
     "Median price doubles from 88 to 92 points ($24 to $45), then 3.7x again from 96 to 100 ($97 to $359).",
     "Value Finder"),
    ("Critics agree on a region", "In France alone, critic averages span 86.9 to 90.5 points.", "Critics' Desk"),
    ("A $3,300 wine is exceptional",
     "The priciest wine in the data scored 88, the same as a $24 median wine.", "Value Finder"),
    ("Merlot tastes like Merlot",
     "Merlot is the hardest grape to recognise from its notes (F1 0.08); 38% are mistaken for Cabernet.",
     "Data Lab"),
    ("Old World leads on value",
     "Portuguese Red averages 88.9 points at a $17 median, above Cabernet Sauvignon at $38.", "Market Map"),
]


def kpis(df: pd.DataFrame) -> dict:
    critics = df.loc[df["taster_name"].notna() & (df["taster_name"] != "Unknown"), "taster_name"]
    return {
        "reviews": int(len(df)),
        "countries": int(df["country"].nunique()),
        "critics": int(critics.nunique()),
        "median_price": float(df["price"].median()) if df["price"].notna().any() else float("nan"),
        "bargains": int(((df["points"] >= 92) & (df["price"] <= 25)).sum()),
        "avg_points": float(df["points"].mean()) if len(df) else float("nan"),
    }


def country_summary(df: pd.DataFrame, min_reviews: int = 100) -> pd.DataFrame:
    g = (df.groupby("country", observed=True)
           .agg(n=("points", "size"), pts=("points", "mean"),
                ppd=("points_per_dollar", "median"), price=("price", "median"))
           .reset_index())
    g = g[g["n"] >= min_reviews].copy()
    g["iso3"] = g["country"].map(ISO3)
    g["pts_rank"] = g["pts"].rank(ascending=False, method="min").astype(int)
    g["ppd_rank"] = g["ppd"].rank(ascending=False, method="min").astype(int)
    return g.sort_values("pts", ascending=False).reset_index(drop=True)


def group_summary(df: pd.DataFrame, by: str, min_reviews: int = 20, top: int = 15) -> pd.DataFrame:
    sub = df[df[by].notna() & (df[by] != "Unknown")]
    g = (sub.groupby(by, observed=True)
            .agg(n=("points", "size"), pts=("points", "mean"),
                 price=("price", "median"), ppd=("points_per_dollar", "median"))
            .reset_index())
    g = g[g["n"] >= min_reviews]
    return g.sort_values("n", ascending=False).head(top).sort_values("pts").reset_index(drop=True)


def variance_explained(df: pd.DataFrame, model_r2: float | None = 0.8025) -> pd.DataFrame:
    """Share of the variance in points explained by each single factor, plus the full model."""
    y = df["points"].astype(float)
    tss = ((y - y.mean()) ** 2).sum()
    rows = []
    for label, col in [("Country", "country"), ("Critic", "taster_name"), ("Grape variety", "variety")]:
        m = df.groupby(col, observed=True)["points"].transform("mean")
        rows.append((label, 1 - ((y - m) ** 2).sum() / tss))
    p = df.dropna(subset=["log_price"])
    rows.append(("Price (log)", float(np.corrcoef(p["log_price"], p["points"])[0, 1] ** 2)))
    rows.append(("Review length", float(np.corrcoef(df["desc_len"], df["points"])[0, 1] ** 2)))
    out = pd.DataFrame(rows, columns=["factor", "r2"])
    out["kind"] = "Single factor"
    if model_r2 is not None:
        out = pd.concat([out, pd.DataFrame([{"factor": "Model: words + all factors",
                                              "r2": model_r2, "kind": "Full model"}])])
    return out.sort_values("r2").reset_index(drop=True)


def top_wines(df: pd.DataFrame, n: int = 25) -> pd.DataFrame:
    cols = ["wine_id", "title", "variety", "province", "points", "price", "points_per_dollar", "taster_name"]
    return (df.sort_values(["points", "points_per_dollar"], ascending=[False, False])
              .loc[:, cols].head(n).reset_index(drop=True))
