"""Content-based wine recommender: find wines whose tasting notes read alike.

Each review's description is turned into a TF-IDF vector; similarity is the
cosine between vectors. Rows are L2-normalised, so cosine is a dot product.

Build (writes the artifacts the Streamlit demo loads):
    python -m wine.recommender data/processed/wines.parquet models/

Use:
    rec = WineRecommender.load("models/")
    rec.similar_to(wine_id=1234, k=10, max_price=40, countries=["France"])
    rec.search("crisp citrus, wet stone, bright acidity", k=10)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable, Optional

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

CATALOG_COLS = ["wine_id", "title", "winery", "variety", "country", "province",
                "region_1", "points", "price", "description"]

# Wine style (red / white / rose / sparkling) for the most common varieties, so a
# Cabernet lover is not handed a rosé. Rarer varieties fall back to keyword rules.
RED = ["Pinot Noir", "Cabernet Sauvignon", "Red Blend", "Bordeaux-style Red Blend", "Syrah", "Merlot",
       "Zinfandel", "Malbec", "Sangiovese", "Nebbiolo", "Tempranillo", "Rhône-style Red Blend",
       "Portuguese Red", "Cabernet Franc", "Shiraz", "Grenache", "Tempranillo Blend", "Petite Sirah",
       "Gamay", "Carmenère", "Barbera", "Aglianico", "Nero d'Avola", "Corvina, Rondinella, Molinara",
       "G-S-M", "Sangiovese Grosso", "Primitivo", "Montepulciano", "Pinotage", "Mourvèdre",
       "Petit Verdot", "Blaufränkisch", "Zweigelt", "Touriga Nacional", "Cabernet Sauvignon-Merlot",
       "Tannat", "Dolcetto", "Bonarda", "Monastrell", "Mencía", "Garnacha", "Port", "Cabernet Blend",
       "Syrah-Grenache", "Malbec-Merlot", "Merlot-Cabernet Sauvignon", "Negroamaro", "Lagrein",
       "Nerello Mascalese", "Baga", "Carignan", "Cinsault", "St. Laurent", "Teroldego", "Sagrantino",
       "Petite Verdot", "Refosco", "Lambrusco", "Frappato", "Xinomavro", "Agiorgitiko", "Graciano"]
WHITE = ["Chardonnay", "Riesling", "Sauvignon Blanc", "White Blend", "Pinot Gris", "Grüner Veltliner",
         "Portuguese White", "Bordeaux-style White Blend", "Gewürztraminer", "Viognier", "Pinot Grigio",
         "Chenin Blanc", "Albariño", "Pinot Blanc", "Rhône-style White Blend", "Verdejo", "Torrontés",
         "Vermentino", "Moscato", "Sémillon", "Garganega", "Melon", "Muscat", "Grenache Blanc",
         "Fiano", "Marsanne", "Roussanne", "Friulano", "Verdicchio", "Alvarinho", "Furmint",
         "Sauvignon", "Assyrtiko", "Greco", "Trebbiano", "Pecorino", "Moschofilero", "Loureiro",
         "Jacquère", "Arneis", "Falanghina", "Encruzado", "Godello", "Müller-Thurgau", "Scheurebe",
         "Silvaner", "Sylvaner", "Welschriesling", "Malvasia", "Macabeo", "Viura", "Picpoul",
         "Kerner", "Gros Manseng", "Petit Manseng", "Colombard", "Arinto", "Antão Vaz", "Tokaji",
         "Sherry", "Madeira", "Glera"]
ROSE = ["Rosé", "Rosato", "Rosado"]
SPARKLING = ["Sparkling Blend", "Champagne Blend", "Prosecco", "Cava"]
_STYLE = {**{v: "red" for v in RED}, **{v: "white" for v in WHITE},
          **{v: "rose" for v in ROSE}, **{v: "sparkling" for v in SPARKLING}}


def style_of(variety) -> str:
    """red / white / rose / sparkling / unknown, from the variety name."""
    if not isinstance(variety, str):
        return "unknown"
    if variety in _STYLE:
        return _STYLE[variety]
    v = variety.lower()
    for words, style in [(("sparkling", "champagne", "cava", "franciacorta", "crémant"), "sparkling"),
                         (("rosé", "rosato", "rosado"), "rose"),
                         (("red", "tinto", "rosso", "noir", "cabernet", "merlot", "syrah"), "red"),
                         (("white", "blanc", "bianco", "branco", "riesling", "muscat", "chardonnay"), "white")]:
        if any(w in v for w in words):
            return style
    return "unknown"

VECTORIZER_FILE = "tfidf_vectorizer.joblib"
MATRIX_FILE = "tfidf_matrix.npz"
CATALOG_FILE = "wine_catalog.parquet"


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 1),     # bigrams were tested and matched slightly worse (see notebook)
        min_df=5,               # drop typos and one-off words
        max_df=0.5,             # drop words in most reviews ("wine", "flavors")
        sublinear_tf=True,
        dtype=np.float32,
    )


class WineRecommender:
    def __init__(self, vectorizer: TfidfVectorizer, matrix: sparse.csr_matrix,
                 catalog: pd.DataFrame):
        self.vectorizer = vectorizer
        self.matrix = matrix.tocsr()
        self.catalog = catalog.reset_index(drop=True)
        self._row_of = pd.Series(self.catalog.index, index=self.catalog["wine_id"])

    # ---- build / persist -------------------------------------------------
    @classmethod
    def fit(cls, wines: pd.DataFrame) -> "WineRecommender":
        catalog = wines[CATALOG_COLS].reset_index(drop=True)
        catalog["style"] = catalog["variety"].map(style_of)
        vec = make_vectorizer()
        matrix = vec.fit_transform(catalog["description"])
        return cls(vec, matrix, catalog)

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, out / VECTORIZER_FILE, compress=3)
        sparse.save_npz(out / MATRIX_FILE, self.matrix, compressed=True)
        self.catalog.to_parquet(out / CATALOG_FILE, index=False)

    @classmethod
    def load(cls, model_dir: str | Path) -> "WineRecommender":
        d = Path(model_dir)
        return cls(joblib.load(d / VECTORIZER_FILE),
                   sparse.load_npz(d / MATRIX_FILE),
                   pd.read_parquet(d / CATALOG_FILE))

    # ---- query ------------------------------------------------------------
    def _mask(self, min_price: Optional[float], max_price: Optional[float],
              countries: Optional[Iterable[str]], min_points: Optional[int], styles: Optional[Iterable[str]] = None) -> np.ndarray:
        c = self.catalog
        mask = np.ones(len(c), dtype=bool)
        if min_price is not None:
            mask &= (c["price"] >= min_price).fillna(False).to_numpy()
        if max_price is not None:
            mask &= (c["price"] <= max_price).fillna(False).to_numpy()
        if countries:
            mask &= c["country"].isin(list(countries)).fillna(False).to_numpy()
        if min_points is not None:
            mask &= (c["points"] >= min_points).to_numpy()
        if styles:
            mask &= c["style"].isin(list(styles)).to_numpy()
        return mask

    def _top_k(self, scores: np.ndarray, mask: np.ndarray, k: int,
               exclude_row: Optional[int] = None) -> pd.DataFrame:
        scores = np.where(mask, scores, -np.inf)
        if exclude_row is not None:
            scores[exclude_row] = -np.inf
        k = min(k, int(np.isfinite(scores).sum()))
        if k == 0:
            return self.catalog.iloc[[]].assign(similarity=[])
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return self.catalog.iloc[top].assign(similarity=scores[top].round(3))

    def similar_to(self, wine_id: int, k: int = 10, min_price: float = None,
                   max_price: float = None, countries: Iterable[str] = None,
                   min_points: int = None, exclude_same_winery: bool = True,
                   same_style: bool = True) -> pd.DataFrame:
        """Top-k wines whose notes read most like wine_id's, after filters.

        same_style keeps recommendations to the seed's style (red, white, rosé, sparkling)
        when the seed's style is known.
        """
        row = int(self._row_of[wine_id])
        scores = (self.matrix @ self.matrix[row].T).toarray().ravel()
        mask = self._mask(min_price, max_price, countries, min_points)
        if exclude_same_winery:  # otherwise you mostly get other vintages of the same wine
            mask &= (self.catalog["winery"] != self.catalog.at[row, "winery"]).to_numpy()
        seed_style = self.catalog.at[row, "style"]
        if same_style and seed_style != "unknown":
            mask &= (self.catalog["style"] == seed_style).to_numpy()
        return self._top_k(scores, mask, k, exclude_row=row)

    def search(self, text: str, k: int = 10, min_price: float = None,
               max_price: float = None, countries: Iterable[str] = None,
               min_points: int = None, styles: Iterable[str] = None) -> pd.DataFrame:
        """Top-k wines whose notes best match free text ("smoky, dark fruit, firm tannins")."""
        q = self.vectorizer.transform([text])
        scores = (self.matrix @ q.T).toarray().ravel()
        return self._top_k(scores, self._mask(min_price, max_price, countries, min_points, styles), k)

    def shared_terms(self, wine_id_a: int, wine_id_b: int, n: int = 8) -> list[str]:
        """Terms that contribute most to the similarity of two wines (why they matched)."""
        a = self.matrix[int(self._row_of[wine_id_a])]
        b = self.matrix[int(self._row_of[wine_id_b])]
        contrib = a.multiply(b).tocoo()
        order = np.argsort(-contrib.data)[:n]
        vocab = self.vectorizer.get_feature_names_out()
        return [vocab[j] for j in contrib.col[order]]

    def find(self, query: str, limit: int = 20) -> pd.DataFrame:
        """Look up wines by title substring, for picking a starting wine."""
        hit = self.catalog["title"].str.contains(query, case=False, regex=False, na=False)
        return self.catalog.loc[hit, ["wine_id", "title", "variety", "style", "country", "points", "price"]].head(limit)


def main(wines_path: str, out_dir: str) -> None:
    rec = WineRecommender.fit(pd.read_parquet(wines_path))
    rec.save(out_dir)
    print(f"fitted on {rec.matrix.shape[0]:,} reviews, {rec.matrix.shape[1]:,} terms -> {out_dir}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
