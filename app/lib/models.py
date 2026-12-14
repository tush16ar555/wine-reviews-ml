"""Cached model loaders and prediction helpers (points, price, variety, recommender)."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from . import paths  # noqa: F401
from .paths import MODELS

CAT_COLS = ["country", "province", "variety", "taster_name", "winery", "region_1"]


@st.cache_resource(show_spinner="Loading models...")
def load_points_model():
    return joblib.load(MODELS / "points_model.joblib")


@st.cache_resource(show_spinner="Loading models...")
def load_price_model():
    return joblib.load(MODELS / "price_model.joblib")


@st.cache_resource(show_spinner="Loading models...")
def load_variety_model():
    """(model, classes list)."""
    meta = json.loads((MODELS / "variety_classifier_meta.json").read_text())
    return joblib.load(MODELS / "variety_classifier.joblib"), meta["classes"]


@st.cache_resource(show_spinner="Loading recommender...")
def load_recommender():
    from wine.recommender import WineRecommender
    return WineRecommender.load(MODELS)


def model_card(name: str) -> dict:
    """name in {'points', 'price', 'variety'}: metrics and inputs from the saved JSON cards."""
    f = {"points": "points_model_card.json", "price": "price_model_card.json",
         "variety": "variety_classifier_meta.json"}[name]
    return json.loads((MODELS / f).read_text())


def _features(df: pd.DataFrame) -> pd.DataFrame:
    X = df.copy()
    for c in CAT_COLS:
        X[c] = X[c].fillna("Unknown") if c in X else "Unknown"
    X["description"] = X.get("description", "").fillna("")
    X["desc_len"] = X["description"].str.split().str.len()
    if "price" in X:
        X["log_price"] = np.log1p(X["price"])
    for c in ["log_price", "vintage", "points"]:
        if c not in X:
            X[c] = np.nan
    return X


def predict_points(df: pd.DataFrame) -> np.ndarray:
    """Predicted points for rows with description, price, country, province, variety, taster_name,
    winery, region_1, vintage (missing columns are filled)."""
    m = load_points_model()
    return m.predict(_features(df))


def predict_price(df: pd.DataFrame) -> np.ndarray:
    """Predicted fair price in USD (needs points + the same columns as predict_points)."""
    m = load_price_model()
    return np.expm1(m.predict(_features(df)))


def predict_variety(text: str, top: int = 3) -> list[tuple[str, float]]:
    """Top-n (variety, probability) guesses from a tasting note."""
    m, classes = load_variety_model()
    p = m.predict_proba([text])[0]
    idx = np.argsort(-p)[:top]
    return [(classes[i], float(p[i])) for i in idx]


def similar_wines(wine_id: int, k: int = 5, **filters) -> pd.DataFrame:
    """k wines whose notes read most like this one (see WineRecommender.similar_to for filters)."""
    return load_recommender().similar_to(int(wine_id), k=k, **filters)
