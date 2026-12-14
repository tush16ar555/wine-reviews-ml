"""Data Lab page: loaders for the precomputed model-results files and small pure helpers.

The files in app/data/datalab/ are written by datalab_build.py (run it again after retraining).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

LAB = Path(__file__).resolve().parents[2] / "data" / "datalab"

# A tasting note written for the demo (not from the dataset), so the first run shows something sensible.
DEFAULT_NOTE = ("Aromas of blackcurrant, cedar and graphite lead to a firm, structured palate. "
                "Dense cassis and dark chocolate flavors are framed by fine-grained tannins and "
                "toasty new oak. Built to age; best from 2028.")

# Words the classifier leans on that say nothing about taste (numbers, glue words, review boilerplate).
_NOISE = {"sample", "based", "barrel", "led", "du", "de", "la", "le", "di", "del", "das", "dos",
          "da", "des", "el", "en", "il", "st", "tasted", "wine", "wines", "bottling"}


@st.cache_data
def stats() -> dict:
    return json.loads((LAB / "stats.json").read_text())


@st.cache_data
def table(name: str) -> pd.DataFrame:
    """name: points_eval, points_by_band, price_eval, price_by_band, variety_report,
    variety_confusion, fingerprints."""
    return pd.read_parquet(LAB / f"{name}.parquet")


def available() -> bool:
    return (LAB / "stats.json").exists()


def fingerprint(variety: str, n: int = 12) -> pd.DataFrame:
    """Top words the variety classifier ties to a grape, without numbers and glue words."""
    fp = table("fingerprints")
    fp = fp[fp["variety"] == variety]
    keep = fp["word"].map(lambda w: bool(re.fullmatch(r"[^\W\d_]{3,}", w))
                          and w not in ENGLISH_STOP_WORDS and w not in _NOISE)
    return fp[keep].head(n).reset_index(drop=True)


def baselines(kind: str) -> pd.DataFrame:
    """kind 'points' or 'price': the model ladder from the notebooks, same test split."""
    s = stats()
    if kind == "points":
        return pd.DataFrame(s["points_baselines"], columns=["model", "MAE (points)", "R²"])
    return pd.DataFrame(s["price_baselines"], columns=["model", "MAE ($)", "median % error"])
