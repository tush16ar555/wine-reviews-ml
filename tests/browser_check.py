"""Real-browser walk through the integrated app: chart clicks, cross-page jumps, back/forward.

Start the app first (streamlit run app/Home.py --server.port 8599), then:
    python tests/browser_check.py [--base http://localhost:8599] [--shots reports/figures/app]
Needs `pip install playwright` and Chrome (or `playwright install chromium`).
Prints one line per step and exits non-zero on the first failure.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import Page, sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://localhost:8599")
ap.add_argument("--shots", default="/tmp/wine_browser_check")
ap.add_argument("--chrome", default="/usr/bin/google-chrome")
args = ap.parse_args()
SHOTS = Path(args.shots)
SHOTS.mkdir(parents=True, exist_ok=True)
timings: list[tuple[str, float]] = []


def settle(page: Page, label: str = "", timeout: float = 60) -> float:
    """Wait for the script run to finish (status widget gone, no skeletons); returns seconds."""
    t0 = time.time()
    page.wait_for_timeout(300)
    end = t0 + timeout
    quiet = 0
    while time.time() < end:
        running = page.locator('[data-testid="stStatusWidget"]').count() > 0
        skel = page.locator('[data-testid="stSkeleton"]').count() > 0
        quiet = quiet + 1 if not (running or skel) else 0
        if quiet >= 3:
            break
        page.wait_for_timeout(150)
    dt = time.time() - t0 - 0.75
    if label:
        timings.append((label, dt))
    page.wait_for_timeout(600)  # let Plotly finish drawing
    return dt


def params(page: Page) -> dict:
    return {k: v[0] if len(v) == 1 else v for k, v in parse_qs(urlparse(page.url).query).items()}


def check(cond: bool, msg: str) -> None:
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        sys.exit(1)


def shot(page: Page, name: str) -> None:
    page.screenshot(path=str(SHOTS / f"{name}.png"), full_page=False)


def click_bar(page: Page, chart_index_or_sel, label: str) -> None:
    """Click the bar (or treemap box) whose customdata[0] or y/x label equals `label`."""
    box = page.evaluate("""([sel, label]) => {
        const gds = [...document.querySelectorAll('.js-plotly-plot')];
        const gd = typeof sel === 'number' ? gds[sel] : gds.find(g => g.closest(sel));
        for (const [ti, tr] of gd._fullData.entries()) {
            const n = (tr.x || tr.y || []).length;
            for (let i = 0; i < n; i++) {
                const cd = tr.customdata ? tr.customdata[i] : null;
                const v = Array.isArray(cd) ? cd[0] : cd;
                if (v === label || (tr.y && tr.y[i] === label) || (tr.locations && tr.locations[i] === label)) {
                    const pts = gd.querySelectorAll('.trace')[ti].querySelectorAll('.point, path.choroplethlocation');
                    pts[i].scrollIntoView({block: 'center'});
                    const r = pts[i].getBoundingClientRect(), g = gd.getBoundingClientRect();
                    const l = Math.max(r.left, g.left), rt = Math.min(r.right, g.right);  // visible part
                    const t = Math.max(r.top, g.top), b = Math.min(r.bottom, g.bottom);
                    return {x: (l + rt) / 2, y: (t + b) / 2};
                }
            }
        }
        return null;
    }""", [chart_index_or_sel, label])
    check(box is not None, f"found '{label}' in a chart")
    page.mouse.move(box["x"], box["y"])
    page.wait_for_timeout(250)          # let Plotly register the hover before the click
    page.mouse.click(box["x"], box["y"], delay=80)


def chart_index(page: Page, title_text: str) -> int:
    """Index of the first Plotly chart titled title_text, else the first after a heading with it."""
    return page.evaluate("""(t) => {
        const all = [...document.querySelectorAll('.js-plotly-plot')];
        const byTitle = all.findIndex(g => (((g.layout || {}).title || {}).text || '').includes(t));
        if (byTitle >= 0) return byTitle;
        const heads = [...document.querySelectorAll('h1,h2,h3,h4,p,strong')].filter(h => h.innerText.includes(t));
        if (!heads.length) return -1;
        const gds = [...document.querySelectorAll('.js-plotly-plot')];
        const h = heads[0];
        return gds.findIndex(g => h.compareDocumentPosition(g) & Node.DOCUMENT_POSITION_FOLLOWING);
    }""", title_text)


def crumb_text(page: Page) -> str:
    return " ".join(page.locator('button[kind="tertiary"]').all_inner_texts())


def toast_text(page: Page) -> str:  # noqa: D103
    return " ".join(page.locator('[data-testid="stToast"]').all_inner_texts())


def click_df_row(page: Page, df_index: int, row: int = 0) -> None:
    """Select a row of the n-th st.dataframe (row-marker column at the far left)."""
    frame = page.locator('[data-testid="stDataFrame"]').nth(df_index)
    frame.scroll_into_view_if_needed()
    b = frame.bounding_box()
    page.mouse.click(b["x"] + 18, b["y"] + 35 * (row + 1) + 17)


with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=args.chrome, headless=True)
    page = browser.new_page(viewport={"width": 1500, "height": 1000})

    # 1. Cold load straight onto a deep page URL: no "Page not found" toast
    for path in ["", "value", "market", "critics", "lab"]:
        page.goto(f"{args.base}/{path}")
        settle(page, f"cold load /{path}")
        msg = (toast_text(page) + " ".join(page.locator('[role="dialog"]').all_inner_texts())).lower()
        check("not found" not in msg, f"cold load of /{path} shows no 'Page not found'")

    # 2. Overview: click France on the map -> country drill + URL
    page.goto(f"{args.base}/")
    settle(page, "Overview (world)")
    shot(page, "01_overview")
    if page.locator("path.choroplethlocation").count():
        click_bar(page, 0, "FRA")
    else:  # the map's world shapes come from cdn.plot.ly; offline, use the picker beside it
        print("NOTE map shapes unavailable (no access to cdn.plot.ly); using the country picker")
        page.locator('[data-testid="stSelectbox"]').filter(has_text="Or pick a country").locator("input").click()
        page.keyboard.type("France")
        page.keyboard.press("Enter")
    settle(page, "Overview click France")
    check(params(page).get("country") == "France", f"map click sets country=France in the URL ({page.url})")
    check("France" in crumb_text(page), "breadcrumb shows France")
    check(page.get_by_text("See ").count() > 0 and page.get_by_role("link", name="Market Map").count() > 0,
          "'See this in' links appear")

    # 3. Click a region bar, then the top wine -> wine card
    click_bar(page, chart_index(page, "Regions"), "Bordeaux")
    settle(page, "Overview click Bordeaux")
    check(params(page).get("region") == "Bordeaux", "region bar click sets region=Bordeaux")
    shot(page, "02_overview_drill")
    page.get_by_text("Top-rated wines here").scroll_into_view_if_needed()
    click_df_row(page, 0, 0)
    settle(page, "open wine card")
    check("wine" in params(page), "table row opens the wine card (wine= in URL)")
    for want in ["Critic's score", "Model's fair price", "Bargain gap", "Grape guess", "Critic's lean",
                 "read alike"]:
        check(page.get_by_text(want).count() > 0, f"wine card shows {want}")
    shot(page, "03_wine_card")
    wine_url = page.url

    # 4. Jump from the card to the region on Market Map
    page.get_by_role("button", name="Bordeaux on Market Map").click()
    settle(page, "card -> Market Map")
    check(urlparse(page.url).path.endswith("/market"), f"card jump lands on Market Map ({page.url})")
    q = params(page)
    check(q.get("country") == "France" and q.get("region") == "Bordeaux" and "wine" not in q,
          "Market Map keeps France > Bordeaux and closes the wine")

    # 5. Treemap click (the old gap): Bordeaux -> a grape
    idx = chart_index(page, "Where the volume")
    grape = page.evaluate("(i) => document.querySelectorAll('.js-plotly-plot')[i]._fullData[0].customdata[0][0]", idx)
    click_bar(page, idx, grape)
    settle(page, "Market Map treemap click")
    check(params(page).get("variety") == grape, f"treemap box click drills into {grape}")
    shot(page, "04_market_map_treemap")

    # 6. Winery bar -> winery level, then browser back/forward
    idx = chart_index(page, "Top wineries")
    winery = page.evaluate("(i) => document.querySelectorAll('.js-plotly-plot')[i]._fullData[0].customdata[0][0]", idx)
    click_bar(page, idx, winery)
    settle(page, "Market Map winery click")
    check(params(page).get("winery") == winery, f"winery click sets winery={winery}")
    check(page.get_by_text(f"Winery profile: {winery}").count() > 0, "winery profile shows")
    shot(page, "05_market_map_winery")
    page.go_back()
    settle(page, "browser back")
    check("winery" not in params(page) and params(page).get("variety") == grape, "Back returns to the grape level")
    check(winery not in crumb_text(page), "breadcrumb follows Back")
    page.go_forward()
    settle(page, "browser forward")
    check(params(page).get("winery") == winery, "Forward returns to the winery")

    # 7. 'See this in' -> Critics' Desk, click a critic -> app-wide critic focus
    page.get_by_role("link", name="Critics' Desk").first.click()
    settle(page, "See in -> Critics' Desk")
    check(urlparse(page.url).path.endswith("/critics") and params(page).get("winery") == winery,
          "'See this in' keeps the selection on Critics' Desk")
    page.goto(f"{args.base}/critics?country=Portugal")
    settle(page, "Critics' Desk (Portugal)")
    idx = chart_index(page, "90s awarded per 89")
    critic = page.evaluate("(i) => document.querySelectorAll('.js-plotly-plot')[i]._fullData[0].customdata[0][0]", idx)
    click_bar(page, idx, critic)
    settle(page, "Critics' Desk critic click")
    check(params(page).get("critic") == critic, f"critic click sets the focus critic={critic}")
    check(page.get_by_role("button", name=f"{critic} ✕").count() > 0, "critic chip in the breadcrumb")
    shot(page, "06_critics_desk")

    # 8. Value Finder with that critic focus: ranking bar click drills
    page.get_by_role("link", name="Value Finder").first.click()
    settle(page, "See in -> Value Finder")
    check(params(page).get("critic") == critic, "Value Finder keeps the critic focus")
    idx = chart_index(page, "Best value by")
    region = page.evaluate("(i) => { const d=document.querySelectorAll('.js-plotly-plot')[i]._fullData[0]; return d.customdata[d.customdata.length-1][0]; }", idx)
    click_bar(page, idx, region)
    settle(page, "Value Finder ranking click")
    check(params(page).get("region") == region, f"value ranking click drills into {region}")
    shot(page, "07_value_finder")

    # 9. Filters persist across pages and in the URL; region + vintage filters
    page.goto(f"{args.base}/lab?c=Italy&vin=2005-2012&pts=88-100")
    settle(page, "Data Lab with URL filters")
    check(page.get_by_text("Vintage 2005-2012").count() > 0, "vintage filter read from the URL")
    shot(page, "08_data_lab")
    page.get_by_role("link", name="Overview").first.click()
    settle(page, "Data Lab -> Overview")
    q = params(page)
    check(q.get("c") == "Italy" and q.get("vin") == "2005-2012" and q.get("pts") == "88-100",
          f"filters carried to Overview ({page.url})")

    # 10. Myth carousel jumps to its proof page
    page.goto(f"{args.base}/")
    settle(page)
    page.get_by_role("button", name="See the proof on").click()
    settle(page, "myth -> proof page")
    check(urlparse(page.url).path.endswith("/value"), "first myth links to Value Finder")

    # 11. Wine card jump to Data Lab carries the note
    page.goto(wine_url)
    settle(page)
    page.get_by_role("button", name="Score this note").click()
    settle(page, "card -> Data Lab")
    check(urlparse(page.url).path.endswith("/lab"), "card jump lands on Data Lab")
    check(page.get_by_text("A held-out review").count() + page.get_by_text("points model").count() > 0,
          "Data Lab scores the wine's own note")

    # 12. Warm page loads
    for path in ["", "value", "market", "critics", "lab"]:
        page.goto(f"{args.base}/{path}?country=US")
        settle(page, f"load /{path} (US)")
    browser.close()

print("\nTimings (s):")
for label, dt in timings:
    print(f"  {dt:5.2f}  {label}")
