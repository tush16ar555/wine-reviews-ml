"""Precompute the Data Lab page's model-results tables (run once, offline).

Re-scoring the 24k test rows with LightGBM takes about a minute, too slow for a page load,
so this writes small files the page reads instead:

    python app/lib/pages/datalab_build.py

Outputs (app/data/datalab/):
    points_eval.parquet     test rows: actual, predicted points, price (sampled to 4,000)
    points_by_band.parquet  MAE / bias by price band
    price_eval.parquet      test rows: actual, predicted price (sampled to 4,000)
    price_by_band.parquet   median % error / MAE $ by price band
    variety_report.parquet  precision / recall / F1 / support per variety
    variety_confusion.parquet  row-normalised confusion matrix (actual x predicted)
    fingerprints.parquet    top words per variety (classifier weights)
    stats.json              data notes, baselines, 150k overlap numbers

The split reproduces notebooks 02/03 exactly: train_test_split(test_size=0.2, random_state=42)
on the full table (points) and on priced rows (price), after 'Unknown' fill of categoricals.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, mean_absolute_error, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "processed" / "wines.parquet"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
RAW_130K = ROOT.parent / "winemag-data-130k-v2.csv"
RAW_150K = ROOT.parent / "winemag-data_first150k.csv"
OUT = ROOT / "app" / "data" / "datalab"
SEED = 42
CATEGORICAL = ["country", "province", "variety", "taster_name", "region_1", "winery"]
BANDS = [0, 15, 25, 40, 75, 150, np.inf]
BAND_LABELS = ["<$15", "$15-25", "$25-40", "$40-75", "$75-150", "$150+"]

# Baselines as printed by the notebooks (test set, same split).
POINTS_BASELINES = [("Mean (no model)", 2.523, 0.000), ("Ridge: metadata only", 1.560, 0.589),
                    ("Ridge: text only", 1.342, 0.693), ("Ridge: text + metadata", 1.121, 0.785),
                    ("LightGBM: text + metadata", 1.067, 0.803)]
PRICE_BASELINES = [("Median price (no model)", 18.85, 0.444), ("Ridge: metadata only", 10.93, 0.216),
                   ("Ridge: text only", 14.08, 0.295), ("Ridge: text + metadata", 10.35, 0.201),
                   ("LightGBM: text + metadata", 9.55, 0.180)]


def _model_frame() -> pd.DataFrame:
    df = pd.read_parquet(DATA)
    for col in CATEGORICAL:
        df[col] = df[col].astype(object).where(df[col].notna(), "Unknown")
    return df


def _band(price: pd.Series) -> pd.Categorical:
    return pd.cut(price, BANDS, labels=BAND_LABELS, right=False)


def points_eval(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    _, test = train_test_split(df, test_size=0.2, random_state=SEED)
    pred = joblib.load(MODELS / "points_model.joblib").predict(test)
    ev = pd.DataFrame({"wine_id": test["wine_id"].to_numpy(), "actual": test["points"].to_numpy(),
                       "predicted": pred, "price": test["price"].to_numpy(),
                       "desc_len": test["desc_len"].to_numpy()})
    ev["error"] = ev["predicted"] - ev["actual"]
    ev["band"] = _band(ev["price"]).astype(object)
    ev["band"] = ev["band"].fillna("No price")
    by = (ev.groupby("band", sort=False)
            .agg(reviews=("error", "size"), mae=("error", lambda e: e.abs().mean()),
                 bias=("error", "mean"))
            .reindex(BAND_LABELS + ["No price"]).reset_index())
    print(f"points: MAE {mean_absolute_error(ev['actual'], ev['predicted']):.3f} on {len(ev):,}")
    return ev.sample(min(4000, len(ev)), random_state=SEED), by


def price_eval(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    priced = df[df["price"].notna()].copy()
    _, test = train_test_split(priced, test_size=0.2, random_state=SEED)
    pred = np.expm1(joblib.load(MODELS / "price_model.joblib").predict(test))
    ev = pd.DataFrame({"wine_id": test["wine_id"].to_numpy(), "actual": test["price"].to_numpy(),
                       "predicted": pred, "points": test["points"].to_numpy()})
    ev["pct_error"] = (ev["predicted"] - ev["actual"]) / ev["actual"]
    ev["band"] = _band(ev["actual"]).astype(object)
    by = (ev.groupby("band", sort=False)
            .agg(reviews=("pct_error", "size"),
                 median_signed_pct=("pct_error", "median"),
                 median_abs_pct=("pct_error", lambda e: e.abs().median()),
                 mae_dollars=("pct_error", lambda e: (ev.loc[e.index, "predicted"] - ev.loc[e.index, "actual"]).abs().mean()))
            .reindex(BAND_LABELS).reset_index())
    print(f"price: MAE ${mean_absolute_error(ev['actual'], ev['predicted']):.2f} on {len(ev):,}")
    return ev.sample(min(4000, len(ev)), random_state=SEED), by


def variety_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    meta = json.loads((MODELS / "variety_classifier_meta.json").read_text())
    classes = meta["classes"]
    pr = pd.read_csv(REPORTS / "variety_test_predictions.csv")
    p, r, f, s = precision_recall_fscore_support(pr["actual"], pr["predicted"], labels=classes, zero_division=0)
    report = pd.DataFrame({"variety": classes, "precision": p, "recall": r, "f1": f, "support": s})
    cm = confusion_matrix(pr["actual"], pr["predicted"], labels=classes, normalize="true")
    conf = pd.DataFrame(cm, index=classes, columns=classes)
    conf.index.name = "actual"

    # Word weights: average the LinearSVC coefficients over the calibration folds.
    model = joblib.load(MODELS / "variety_classifier.joblib")
    vocab = model.named_steps["tfidf"].get_feature_names_out()
    coefs = np.mean([c.estimator.coef_ for c in model.named_steps["clf"].calibrated_classifiers_], axis=0)
    rows = []
    for i, cls in enumerate(classes):
        top = np.argsort(-coefs[i])[:30]
        rows += [{"variety": cls, "rank": k + 1, "word": vocab[j], "weight": float(coefs[i, j])}
                 for k, j in enumerate(top)]
    return report, conf.reset_index(), pd.DataFrame(rows)


def _norm_desc(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()


def overlap_stats(clean: pd.DataFrame) -> dict:
    """How the older 150k scrape relates to the 130k one, matched on the exact review text."""
    if not RAW_150K.exists():
        return {}
    old = pd.read_csv(RAW_150K, index_col=0)
    old_desc = set(_norm_desc(old["description"]))
    new_desc = set(_norm_desc(clean["description"]))
    both = old_desc & new_desc
    out = {
        "rows_150k": int(len(old)),
        "unique_reviews_150k": int(len(old_desc)),
        "duplicate_rows_150k": int(len(old) - len(old_desc)),
        "unique_reviews_130k_clean": int(len(new_desc)),
        "shared_reviews": int(len(both)),
        "only_in_150k": int(len(old_desc - new_desc)),
        "only_in_130k": int(len(new_desc - old_desc)),
        "columns_150k": [c for c in old.columns],
        "columns_missing_in_150k": [c for c in ["taster_name", "taster_twitter_handle", "title"] if c not in old.columns],
    }
    # Where both have the review, do the scores and prices agree?
    o = old.assign(d=_norm_desc(old["description"])).drop_duplicates("d").set_index("d")
    n = clean.assign(d=_norm_desc(clean["description"])).drop_duplicates("d").set_index("d")
    j = n[["points", "price"]].join(o[["points", "price"]], rsuffix="_150k", how="inner")
    out["same_points_share"] = float((j["points"] == j["points_150k"]).mean())
    pj = j.dropna(subset=["price", "price_150k"])
    out["same_price_share"] = float((pj["price"] == pj["price_150k"]).mean())
    return out


def data_notes(clean: pd.DataFrame) -> dict:
    notes = {"clean_rows": int(len(clean)),
             "price_missing_share": float(clean["price"].isna().mean()),
             "vintage_missing_share": float(clean["vintage"].isna().mean()),
             "critic_unknown_share": float((clean["taster_name"].fillna("Unknown") == "Unknown").mean()),
             "r_words_points": float(clean[["desc_len", "points"]].corr().iloc[0, 1])}
    p = clean.dropna(subset=["log_price"])
    notes["r_logprice_points"] = float(p[["log_price", "points"]].corr().iloc[0, 1])
    if RAW_130K.exists():
        raw = pd.read_csv(RAW_130K, index_col=0)
        notes["raw_rows_130k"] = int(len(raw))
        notes["duplicates_removed"] = int(len(raw) - len(raw.drop_duplicates(subset=["description", "title"])))
        notes["dropped_no_country_or_variety"] = int(notes["raw_rows_130k"] - notes["duplicates_removed"] - len(clean))
    return notes


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = _model_frame()
    pe, pb = points_eval(df)
    pe.to_parquet(OUT / "points_eval.parquet", index=False)
    pb.to_parquet(OUT / "points_by_band.parquet", index=False)
    ce, cb = price_eval(df)
    ce.to_parquet(OUT / "price_eval.parquet", index=False)
    cb.to_parquet(OUT / "price_by_band.parquet", index=False)
    rep, conf, fp = variety_tables()
    rep.to_parquet(OUT / "variety_report.parquet", index=False)
    conf.to_parquet(OUT / "variety_confusion.parquet", index=False)
    fp.to_parquet(OUT / "fingerprints.parquet", index=False)
    clean = pd.read_parquet(DATA)
    stats = {"data": data_notes(clean), "overlap_150k": overlap_stats(clean),
             "points_baselines": POINTS_BASELINES, "price_baselines": PRICE_BASELINES}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    sys.exit(main())
