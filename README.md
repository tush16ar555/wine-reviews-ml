# Wine Reviews ML: what makes a great wine, and can a model read a tasting note?

An end-to-end data science project on about 120k professional wine reviews from *Wine Enthusiast*. It covers exploration, modelling (score and price prediction, guessing the grape variety from the text, similar-wine recommendations) and an interactive app.

> Status: work in progress. Exploration and the models are done. The app and report are being added.

## Model results
| Task | Model | Result |
|---|---|---|
| Predict points (80-100) | TF-IDF + categorical encoders + LightGBM | MAE **1.07 pts**, R² **0.80**, 86% within ±2 pts |
| Predict price | same pipeline on log price | median error **18%**, MAE \$9.55, 64% within 25% (weak above \$150) |
| Guess variety from the text (top 20) | TF-IDF + calibrated LinearSVC, grape names masked | accuracy **63%**, top-3 **84%** (majority baseline 14%) |
| Similar wines | TF-IDF cosine similarity with filters | see `04_recommender.ipynb` |

## Highlights so far
| | |
|---|---|
| ![](reports/figures/countries.png) | ![](reports/figures/words.png) |

* Log price and score correlate at **r = 0.62**, and review length and score at **r = 0.52**. Critics write more about wines they love.
* **1,598 wines score 92 points or more for \$25 or less**, led by Riesling and Portuguese reds.
* Austria and Germany score highest on average. Chile, Portugal and Argentina give the most points per dollar.
* Taster averages range from 86.9 to 90.6, but this is confounded with the regions each taster covers.

The full walkthrough is in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb).

## Project layout
```
data/processed/wines.parquet   cleaned dataset (119,928 reviews)
notebooks/01_eda.ipynb         exploration and findings
notebooks/02-04_*              models (points/price, variety, recommender)
src/wine/                      reusable code (cleaning, features, models)
app/                           Streamlit app
reports/figures/               saved charts
models/                        trained model artefacts
```

## Reproduce
```bash
pip install -r requirements.txt
# raw data: https://www.kaggle.com/datasets/zynicide/wine-reviews -> data/raw/
PYTHONPATH=src python -m wine.clean data/raw/winemag-data-130k-v2.csv data/processed/wines.parquet
jupyter lab notebooks/
```

## Data
The data is the [Wine Reviews dataset](https://www.kaggle.com/datasets/zynicide/wine-reviews) by zackthoutt, scraped from WineEnthusiast in November 2017 and licensed CC BY-NC-SA 4.0. Cleaning removes 9,983 duplicate reviews, extracts the vintage from the title and adds `log_price`, `desc_len` and `points_per_dollar`.
