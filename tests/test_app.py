"""End-to-end checks of the integrated app with Streamlit's AppTest (no browser).

Run from the repo root:  pytest tests/test_app.py -q
Every page is rendered at every drill level, with filters, the critic focus and the wine card,
and the cross-page jumps are followed. Chart clicks are covered in the browser check
(tests/browser_check.py); here drill state is set directly, which is what a click does.
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

HOME = str(Path(__file__).resolve().parents[1] / "app" / "Home.py")
PAGES = ["pages/1_Overview.py", "pages/2_Value_Finder.py", "pages/3_Market_Map.py",
         "pages/4_Critics_Desk.py", "pages/5_Data_Lab.py"]
EMPTY = {"country": None, "province": None, "variety": None, "winery": None, "wine_id": None, "critic": None}
SELECTIONS = {
    "world": {},
    "country": {"country": "France"},
    "region": {"country": "France", "province": "Bordeaux"},
    "region+variety": {"country": "US", "province": "California", "variety": "Pinot Noir"},
    "variety only": {"variety": "Merlot"},
    "winery": {"country": "US", "province": "California", "winery": "Williams Selyem"},
    "full path": {"country": "France", "province": "Bordeaux", "variety": "Bordeaux-style Red Blend",
                  "winery": "Château la Fleur-Pétrus", "critic": "Roger Voss"},
    "critic focus": {"critic": "Roger Voss"},
    "critic + country": {"critic": "Roger Voss", "country": "Portugal"},
}
WINE_ID = None


def app() -> AppTest:
    at = AppTest.from_file(HOME, default_timeout=240)
    at.run()
    assert not at.exception, at.exception
    return at


def run_page(at: AppTest, page: str, **sel) -> float:
    at.session_state["drill"] = {**EMPTY, **sel}
    at.switch_page(page)
    t = time.time()
    at.run()
    return time.time() - t


@pytest.fixture(scope="module")
def at():
    return app()


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("level", list(SELECTIONS))
def test_page_at_every_level(at, page, level):
    run_page(at, page, **SELECTIONS[level])
    assert not at.exception, [e.value for e in at.exception]
    assert at.title or at.subheader, "page drew nothing"


@pytest.mark.parametrize("page", PAGES)
def test_page_with_filters(at, page):
    at.session_state["f_regions"] = ["Bordeaux", "Napa"]
    at.session_state["f_vintage"] = (2005, 2012)
    at.session_state["f_price"] = (10, 60)
    try:
        run_page(at, page)
        assert not at.exception, [e.value for e in at.exception]
        assert any("Region: Bordeaux" in c.value for c in at.caption)
    finally:
        at.session_state["f_regions"] = []
        at.session_state["f_vintage"] = (1990, 2017)
        at.session_state["f_price"] = (0, 500)


@pytest.mark.parametrize("page", PAGES)
def test_pages_load_fast_when_warm(at, page):
    run_page(at, page)          # warm the caches
    assert run_page(at, page) < 2.0


def test_wine_card_has_every_layer(at):
    run_page(at, PAGES[0], country="France", province="Bordeaux", wine_id=_a_wine())
    assert not at.exception, [e.value for e in at.exception]
    labels = [m.label for m in at.metric]
    for want in ["Critic's score", "Model's score", "Price", "Model's fair price", "Bargain gap"]:
        assert want in labels
    text = " ".join(m.value for m in at.markdown)
    assert "Grape guess from the note" in text and "Critic's lean" in text
    assert len(at.dataframe) >= 1                       # similar wines


@pytest.mark.parametrize("key,page,expect", [
    ("_shell_card_mm", "Market Map", {"country": "France", "province": "Bordeaux"}),
    ("_shell_card_winery", "Market Map", {"winery": "*"}),
    ("_shell_card_vf", "Value Finder", {"variety": "*"}),
    ("_shell_card_cd", "Critics' Desk", {"critic": "*"}),
    ("_shell_card_dl", "Data Lab", {}),
])
def test_wine_card_jumps(at, key, page, expect):
    # (range sliders can't be checked here: AppTest re-sends a range slider as a single number
    # after a click, a test-harness bug; the browser check covers them)
    at.session_state["f_styles"] = ["red"]
    run_page(at, PAGES[0], country="France", province="Bordeaux", wine_id=_a_wine())
    at.button(key=key).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["f_styles"] == ["red"], "filters lost on the jump"
    at.session_state["f_styles"] = []
    d = at.session_state["drill"]
    assert d["wine_id"] is None
    for k, v in expect.items():
        assert d[k] and (v == "*" or d[k] == v)
    assert any(page in (h.value or "") for h in at.title), [h.value for h in at.title]
    if page == "Data Lab":
        assert at.session_state["dl_real"] == _a_wine()


def test_breadcrumb_goes_back_up(at):
    run_page(at, PAGES[2], country="US", province="California", variety="Pinot Noir")
    at.button(key="_shell_crumb_1").click().run()      # "› US"
    d = at.session_state["drill"]
    assert d["country"] == "US" and d["province"] is None and d["variety"] is None
    at.button(key="_shell_crumb_0").click().run()      # "World"
    assert at.session_state["drill"]["country"] is None


def test_critic_chip_clears_focus(at):
    run_page(at, PAGES[1], critic="Roger Voss", country="Portugal")
    at.button(key="_shell_crumb_critic").click().run()
    d = at.session_state["drill"]
    assert d["critic"] is None and d["country"] == "Portugal"


def test_url_round_trip_and_back_forward(at):
    run_page(at, PAGES[2], country="Italy", province="Tuscany", critic="Kerin O’Keefe")
    qp = dict(at.query_params)
    assert qp["country"] in ("Italy", ["Italy"]) and qp["region"] in ("Tuscany", ["Tuscany"])
    # simulate the browser going back to a different URL: state must follow the URL
    at.query_params.clear()
    at.query_params["country"] = "Spain"
    at.run()
    d = at.session_state["drill"]
    assert d["country"] == "Spain" and d["province"] is None and d["critic"] is None


def test_overview_myth_links_to_its_proof(at):
    run_page(at, PAGES[0])
    at.button(key="ov_proof").click().run()
    assert not at.exception
    assert any("Value Finder" in (h.value or "") for h in at.title)


def _a_wine() -> int:
    import pandas as pd
    global WINE_ID
    if WINE_ID is None:
        df = pd.read_parquet(Path(HOME).parents[1] / "data" / "processed" / "wines.parquet",
                             columns=["wine_id", "province", "price", "taster_name"])
        WINE_ID = int(df[(df.province == "Bordeaux") & df.price.notna() & (df.taster_name != "Unknown")
                         & df.taster_name.notna()].wine_id.iloc[0])
    return WINE_ID
