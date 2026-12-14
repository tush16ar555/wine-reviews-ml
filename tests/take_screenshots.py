"""Screenshots of the integrated app for the README (reports/figures/app/dashboard_*.png).

Start the app (streamlit run app/Home.py --server.port 8599), then: python tests/take_screenshots.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.argv += [] if "--base" in sys.argv else []
BASE = "http://localhost:8599"
OUT = Path(__file__).resolve().parents[1] / "reports" / "figures" / "app"
SHOTS = [  # name, url, heading to scroll to (None = top)
    ("overview", "/?country=France", None),
    ("market_map", "/market", "Where the volume"),
    ("drill_winery", "/market?country=US&region=California&variety=Pinot+Noir&winery=Williams+Selyem", "Winery profile"),
    ("value_finder", "/value?country=Portugal", "Price against score"),
    ("critics_desk", "/critics?critic=Virginie+Boone", "The 90-point line"),
    ("wine_card", "/?country=France&region=Bordeaux&wine=53", None),
    ("data_lab", "/lab", None),
]


def settle(page) -> None:
    page.wait_for_timeout(500)
    for _ in range(200):
        if not page.locator('[data-testid="stStatusWidget"]').count():
            break
        page.wait_for_timeout(150)
    page.wait_for_timeout(1500)


with sync_playwright() as p:
    browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True)
    page = browser.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1)
    for name, url, heading in SHOTS:
        page.goto(BASE + url)
        settle(page)
        if heading:
            page.get_by_role("heading", name=heading).first.evaluate(
                "h => h.scrollIntoView({block: 'start'})")
            page.wait_for_timeout(800)
        page.screenshot(path=str(OUT / f"dashboard_{name}.png"))
        print("saved", name)
    browser.close()
