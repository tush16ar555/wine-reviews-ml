"""Clean the Wine Enthusiast 130k reviews dataset.

Usage: python -m wine.clean data/raw/winemag-data-130k-v2.csv data/processed/wines.parquet
"""
import re
import sys

import numpy as np
import pandas as pd

VINTAGE_RE = re.compile(r"\b(19[0-9]{2}|20[0-2][0-9])\b")


def extract_vintage(title: str) -> float:
    """Return the first plausible vintage year in a title, or NaN (non-vintage)."""
    m = VINTAGE_RE.search(str(title))
    return float(m.group(1)) if m else np.nan


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
    df = df.drop_duplicates(subset=["description", "title"]).copy()
    df = df.dropna(subset=["country", "variety"])  # a handful of rows only
    df = df.drop(columns=["taster_twitter_handle"])
    for col in ["country", "province", "region_1", "region_2", "variety", "winery",
                "designation", "taster_name"]:
        df[col] = df[col].astype("string").str.strip()
    df["taster_name"] = df["taster_name"].fillna("Unknown")
    df["vintage"] = df["title"].map(extract_vintage)
    df["log_price"] = np.log1p(df["price"])
    df["desc_len"] = df["description"].str.split().str.len()
    df["points_per_dollar"] = df["points"] / df["price"]
    df = df.reset_index(drop=True)
    df.insert(0, "wine_id", df.index)
    return df


def main(src: str, dst: str) -> None:
    df = clean(pd.read_csv(src, index_col=0))
    df.to_parquet(dst, index=False)
    print(f"wrote {len(df):,} rows to {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
