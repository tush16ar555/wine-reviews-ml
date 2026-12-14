"""Cached data loading and filtering. Every page reads wines through these."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from . import paths  # noqa: F401  (adds src/ to sys.path)
from .paths import DATA, MODELS, RAW_150K
from wine.recommender import style_of

PRICE_BANDS = [0, 15, 25, 50, 100, 200, 5000]
PRICE_LABELS = ["<$15", "$15-25", "$25-50", "$50-100", "$100-200", "$200+"]
FAIR_FILE = MODELS / "fair_price.parquet"


@st.cache_data(show_spinner="Loading 120k reviews...")
def load_wines() -> pd.DataFrame:
    """All 119,928 cleaned reviews, one row per wine_id.

    Columns: wine_id, country, description, designation, points, price, province, region_1,
    region_2, taster_name ('Unknown' if missing), title, variety, winery, vintage, log_price,
    desc_len (words), points_per_dollar, plus added: style, price_band.
    """
    df = pd.read_parquet(DATA)
    df["taster_name"] = df["taster_name"].str.replace("\xa0", " ", regex=False)
    df["style"] = df["variety"].map(style_of)
    df["price_band"] = pd.cut(df["price"], PRICE_BANDS, labels=PRICE_LABELS)
    return df


@st.cache_data(show_spinner="Loading fair prices...")
def load_fair() -> pd.DataFrame:
    """wine_id, fair_price, held_out: the price model's fair price for every priced wine,
    precomputed (build with `python -m app.lib.pages.value_finder_data`). Scored live (~15 s)
    if the file is missing."""
    if FAIR_FILE.exists():
        return pd.read_parquet(FAIR_FILE)
    from .models import load_price_model
    from .pages.value_finder_data import build_fair_prices
    return build_fair_prices(load_wines(), load_price_model())


@st.cache_data(show_spinner=False)
def critic_lean() -> pd.Series:
    """Points each named critic sits above (+) or below (-) peers on the same country and grape,
    shrunk for small samples. Index: critic name. See lib.pages.critics_data.critic_lean."""
    from .pages.critics_data import critic_lean as _lean
    return _lean(load_wines())


def apply_filters(df: pd.DataFrame, f: dict) -> pd.DataFrame:
    """Filter by the dict from state.get_filters(). Empty lists mean 'all'.
    Wines with no price (or vintage) are kept unless that range was narrowed."""
    m = np.ones(len(df), dtype=bool)
    for key, col in [("countries", "country"), ("regions", "province"), ("varieties", "variety"),
                     ("critics", "taster_name"), ("styles", "style")]:
        if f.get(key):
            m &= df[col].isin(f[key]).fillna(False).to_numpy(dtype=bool)
    lo, hi = f.get("points", (80, 100))
    m &= df["points"].between(lo, hi).to_numpy()
    for key, col in [("price", "price"), ("vintage", "vintage")]:
        lo, hi = f.get(key, (None, None))
        if lo is not None or hi is not None:
            m &= df[col].between(lo if lo is not None else -np.inf,
                                 hi if hi is not None else np.inf).fillna(False).to_numpy(dtype=bool)
    return df[m]


DRILL_COLS = {"country": "country", "province": "province", "variety": "variety",
              "winery": "winery", "critic": "taster_name"}


def apply_drill(df: pd.DataFrame, drill: dict, ignore: tuple = ()) -> pd.DataFrame:
    """Narrow df to the selection (country, province, variety, winery, critic focus),
    skipping the keys in `ignore`."""
    for k, col in DRILL_COLS.items():
        if drill.get(k) and k not in ignore:
            df = df[df[col] == drill[k]]
    return df


def filtered_wines(ignore: tuple = ()) -> pd.DataFrame:
    """Wines after the sidebar filters AND the current selection. `ignore` drops selection keys a
    page shows side by side instead of filtering on, e.g. Critics' Desk passes ('critic',) so it
    can still compare critics, and Market Map passes ('winery',) to list the wineries."""
    from .state import get_drill, get_filters
    return apply_drill(apply_filters(load_wines(), get_filters()), get_drill(), ignore)


def get_wine(wine_id: int) -> pd.Series:
    """One wine as a Series (raises KeyError if unknown)."""
    df = load_wines()
    row = df.loc[df["wine_id"] == int(wine_id)]
    if row.empty:
        raise KeyError(wine_id)
    return row.iloc[0]


@st.cache_data
def summarise(df: pd.DataFrame, by: str | list[str], min_n: int = 1) -> pd.DataFrame:
    """Standard summary per group: n, avg_points, median_price, ppd (median points per dollar),
    share_92_under_25. Sorted by n desc."""
    g = df.groupby(by, observed=True)
    out = pd.DataFrame({
        "n": g.size(),
        "avg_points": g["points"].mean().round(2),
        "median_price": g["price"].median(),
        "ppd": g["points_per_dollar"].median().round(2),
        "share_92_under_25": g.apply(lambda x: ((x["points"] >= 92) & (x["price"] <= 25)).mean(), include_groups=False).round(4),
    }).reset_index()
    return out[out["n"] >= min_n].sort_values("n", ascending=False).reset_index(drop=True)


@st.cache_data(show_spinner="Reading the older 150k scrape...")
def load_raw_150k() -> pd.DataFrame | None:
    """The older 150k CSV (no critic/title/vintage). None if the file is not present (e.g. on Spaces)."""
    if not RAW_150K.exists():
        return None
    return pd.read_csv(RAW_150K, index_col=0)
