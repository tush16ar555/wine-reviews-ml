# Wine Reviews ML: what makes a great wine, and can a model read a tasting note?

An end-to-end data science project on about 120k professional wine reviews from *Wine Enthusiast*. It covers exploration, modelling (score and price prediction, guessing the grape variety from the text, similar-wine recommendations) and an interactive app.

> Status: exploration, the models and the interactive app are done. Deployment to Hugging Face Spaces is next.

## Model results
| Task | Model | Result |
|---|---|---|
| Predict points (80-100) | TF-IDF + categorical encoders + LightGBM | MAE **1.07 pts**, R² **0.80**, 86% within ±2 pts |
| Predict price | same pipeline on log price | median error **18%**, MAE \$9.55, 64% within 25% (weak above \$150) |
| Guess variety from the text (top 20) | TF-IDF + calibrated LinearSVC, grape names masked | accuracy **63%**, top-3 **84%** (majority baseline 14%) |
| Similar wines | TF-IDF cosine similarity with filters | see [`notebooks/recommender.ipynb`](notebooks/recommender.ipynb) |

## Highlights so far
| | |
|---|---|
| ![](reports/figures/countries.png) | ![](reports/figures/words.png) |

* Log price and score correlate at **r = 0.62**, and review length and score at **r = 0.52**. Critics write more about wines they love.
* **1,598 wines score 92 points or more for \$25 or less**, led by Riesling and Portuguese reds.
* Austria and Germany score highest on average. Chile, Portugal and Argentina give the most points per dollar.
* Taster averages range from 86.9 to 90.6, but this is confounded with the regions each taster covers.

The full walkthrough is in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb).

## The app: Wine, Uncorked
One Streamlit app with five pages, one per audience, that share a single selection. Click a country, region, grape, winery or critic on any chart and every page follows it.

| Page | For | What it answers |
|---|---|---|
| 🌍 Overview | executives, recruiters | the headline numbers, a world map, what actually explains a score, and eight myths with links to their proof |
| 💰 Value Finder | buyers, sommeliers | where 92+ wines cost $25 or less, what each extra point costs, and which wines the price model says are worth more than their price |
| 🗺️ Market Map | marketing, category managers | where the volume and quality sit (a clickable treemap), which grapes over-deliver for their price, the best vintages, and winery profiles |
| 🖋️ Critics' Desk | editorial, media | the jump at 90 points, how critics differ on the same turf, and a critic-adjusted ranking |
| 🧪 Data Lab | data scientists, hiring managers | the three models running live on any tasting note, their honest results, and notes on the data |

**How the pages connect**
* **One selection everywhere.** Sidebar filters (country, region, variety, style, critic, points, price, vintage) and the drill path apply on every page and live in the URL, so any view can be shared as a link. Browser Back and Forward walk the drill.
* **One drill path.** World › country › region or grape › winery › wine, with a shared breadcrumb above every page. A critic you click becomes a focus chip beside it, and the other pages then show only that critic's reviews.
* **"See this in →".** Whenever something is selected, links under the breadcrumb open the same selection on each of the other pages.
* **One wine card.** The deepest level, shared by every page: the critic's score next to the points model's, the price next to the price model's fair price and the bargain gap, the variety model's guess from the note, the critic's lean, five wines whose notes read alike, and buttons to the wine's region, winery, grape bargains, critic and the Data Lab.
* **Myth vs data.** Every page opens with a myth-versus-data card, and the Overview's carousel jumps to the page that proves each one.

| | |
|---|---|
| ![Overview drilled into France](reports/figures/app/dashboard_overview.png) | ![Market Map treemap](reports/figures/app/dashboard_market_map.png) |
| ![Value Finder](reports/figures/app/dashboard_value_finder.png) | ![Critics' Desk](reports/figures/app/dashboard_critics_desk.png) |
| ![Wine card](reports/figures/app/dashboard_wine_card.png) | ![Winery level](reports/figures/app/dashboard_drill_winery.png) |

### Run it
```bash
pip install -r requirements.txt      # app only; requirements-dev.txt adds notebook and test tools
streamlit run app/Home.py          # from the repo root, then open http://localhost:8501
```
The app needs `data/processed/wines.parquet`, the model files in `models/` (including `models/fair_price.parquet`) and the precomputed tables in `app/data/datalab/`. If you retrain a model, rebuild those two with:
```bash
python -m app.lib.pages.value_finder_data      # fair prices for the Value Finder and the wine card
python app/lib/pages/datalab_build.py          # model-result tables for the Data Lab
```
The world map draws its country shapes from Plotly's CDN, so it needs internet access; the rest of the app runs offline. Set `WINE_TIMING=1` to log how long each page run takes.

Useful links: `/?country=France&region=Bordeaux` opens the Overview drilled into Bordeaux, `/market?variety=Merlot` the Market Map for Merlot, `/critics?critic=Roger+Voss` the Critics' Desk for one critic. Filters use short keys: `c`, `r`, `v`, `s`, `t` (country, region, variety, style, critic lists), and `pts`, `price`, `vin` as `lo-hi` ranges.

### Test it
```bash
pip install -r requirements-dev.txt
pytest tests/test_app.py -q                                  # 65 AppTest checks: every page at every drill level, filters, wine card jumps, URL back/forward, page time under 2 s
streamlit run app/Home.py --server.port 8599 &
python tests/browser_check.py                                # 39 steps in real Chrome: chart clicks, cross-page jumps, Back/Forward
python tests/take_screenshots.py                             # refresh the README screenshots
```
How the app is put together (shared state, page contract) is in [`app/CONTRACT.md`](app/CONTRACT.md).

## Project layout
```
data/processed/wines.parquet   cleaned dataset (119,928 reviews)
notebooks/01_eda.ipynb         exploration and findings
notebooks/02-04_*              models (points/price, variety, recommender)
src/wine/                      reusable code (cleaning, features, models)
app/                           Streamlit app (Home.py shell, pages/, lib/ shared code)
tests/                         app tests (AppTest and a real-browser walk-through)
reports/figures/               saved charts
models/                        trained model artefacts
```

## Reproduce
```bash
pip install -r requirements-dev.txt
# raw data: https://www.kaggle.com/datasets/zynicide/wine-reviews -> data/raw/
PYTHONPATH=src python -m wine.clean data/raw/winemag-data-130k-v2.csv data/processed/wines.parquet
jupyter lab notebooks/
```

## Data
The data is the [Wine Reviews dataset](https://www.kaggle.com/datasets/zynicide/wine-reviews) by zackthoutt, scraped from WineEnthusiast in November 2017 and licensed CC BY-NC-SA 4.0. Cleaning removes 9,983 duplicate reviews, extracts the vintage from the title and adds `log_price`, `desc_len` and `points_per_dollar`.
