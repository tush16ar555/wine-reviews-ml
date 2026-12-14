"""Wine, Uncorked: entry point. Run from the repo root:  streamlit run app/Home.py

Renders the shared shell around every page: sidebar filters, the drill breadcrumb
(World > country > region / variety > winery > wine), filter chips and "See this in" links
to the other pages. If a wine is selected, on any page, the shared wine card replaces the page.
Filters and selection live in st.session_state and in the URL (see lib/state.py).
"""
import os
import sys
import time
from pathlib import Path

_T0 = time.perf_counter()

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so pages can `from lib import ...`

import streamlit as st

st.set_page_config(page_title="Wine, Uncorked", page_icon="🍷", layout="wide")

from lib import theme  # noqa: E402,F401  (registers the Plotly template)
from lib.nav import PAGES  # noqa: E402
from lib.state import get_drill, init_state, sync_query_params  # noqa: E402
from lib.ui import inject_css, render_sidebar_filters, shell_header, wine_card  # noqa: E402

pg = st.navigation([st.Page(p.file, title=p.title, icon=p.icon, url_path=p.url, default=(i == 0))
                    for i, p in enumerate(PAGES)])
init_state(pg.url_path)
inject_css()
render_sidebar_filters()
shell_header(pg.title)

sync_query_params()  # before the page: pages may st.stop(), and clicks rerun via drill_to()

wine_id = get_drill()["wine_id"]
try:
    if wine_id:
        wine_card(wine_id)
    else:
        pg.run()
finally:
    if os.environ.get("WINE_TIMING"):  # WINE_TIMING=1 streamlit run app/Home.py logs each run's time
        print(f"[timing] {time.perf_counter() - _T0:5.2f}s /{pg.url_path} "
              f"{'wine card' if wine_id else ''} {get_drill()}", file=sys.stderr, flush=True)
