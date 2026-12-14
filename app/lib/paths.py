"""File locations. The app is run from the repo root: `streamlit run app/Home.py`."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "wines.parquet"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"
RAW_150K = ROOT.parent / "winemag-data_first150k.csv"  # optional, only on the Data Lab page

if str(ROOT / "src") not in sys.path:  # so `import wine.recommender` works
    sys.path.insert(0, str(ROOT / "src"))
