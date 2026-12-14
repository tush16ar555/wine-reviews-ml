"""Market Map: where the market's volume and quality sit, for marketing and category managers.

Drill path (shared): World > country > province > variety > winery > single wine (shared wine
card). The treemap, the variety bubbles and the winery bars are all click-to-drill; the shell
renders the breadcrumb, the sidebar filters and the links to other pages.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from lib.charts import click_treemap
from lib.data import filtered_wines, load_wines
from lib.pages import market_map_charts as charts
from lib.pages import market_map_data as mm
from lib.state import drill_to, get_drill
from lib.ui import kpi_row, money, myth_card, page_header, plot_click, show_data

LEVEL_NAME = {"country": "country", "province": "region", "variety": "grape", "winery": "winery"}

page_header("Market Map", "marketing and category managers",
            "Where the volume is, where the quality is, and where the two don't line up.")

# ---- Myth vs data: computed on the full dataset so the claim does not move with filters ----
everything = load_wines()
pair = mm.variety_stats(everything, [mm.MYTH_UNDERDOG, mm.MYTH_FAMOUS])
u, f = pair.loc[mm.MYTH_UNDERDOG], pair.loc[mm.MYTH_FAMOUS]
myth_card(
    "The famous grapes and regions win.",
    f"{mm.MYTH_UNDERDOG} averages {u.avg_points:.1f} points at a ${u.median_price:.0f} median price, "
    f"above {mm.MYTH_FAMOUS}'s {f.avg_points:.1f} at ${f.median_price:.0f}.",
    f"Wine Enthusiast reviews with a price: {int(u.reviews):,} {mm.MYTH_UNDERDOG} and {int(f.reviews):,} "
    f"{mm.MYTH_FAMOUS} wines. Test any pair below.",
)

drill = get_drill()
PATH = ("country", "province", "variety", "winery")
base = filtered_wines(ignore=PATH)                       # sidebar filters + critic focus
geo = filtered_wines(ignore=("variety", "winery"))       # + country / province
scope = filtered_wines(ignore=("winery",))               # + variety: what the wineries come from

with st.expander("Test the claim: compare any two varieties"):
    counts = base["variety"].value_counts()
    options = counts[counts >= 50].index.tolist()
    if len(options) >= 2:
        c1, c2 = st.columns(2)
        a = c1.selectbox("Variety A", options, key="mm_cmp_a",
                         index=options.index(mm.MYTH_UNDERDOG) if mm.MYTH_UNDERDOG in options else 0)
        b = c2.selectbox("Variety B", options, key="mm_cmp_b",
                         index=options.index(mm.MYTH_FAMOUS) if mm.MYTH_FAMOUS in options else 1)
        cmp = mm.variety_stats(base, [a, b]).round(2).reset_index()
        cmp.columns = ["Variety", "Reviews", "Average points", "Median price ($)"]
        st.dataframe(cmp, hide_index=True, width="stretch")
        st.caption("Uses the sidebar filters and priced reviews. Varieties with 50+ reviews.")
    else:
        st.info("Loosen the sidebar filters to compare varieties.")

if geo.empty:
    st.warning("No reviews match the current filters and drill.")
    st.stop()

kpi_row([
    ("Reviews in view", f"{len(scope):,}"),
    ("Average points", f"{scope['points'].mean():.2f}" if len(scope) else "n/a"),
    ("Median price", f"${scope['price'].median():.0f}" if scope["price"].notna().any() else "n/a"),
    ("Wineries", f"{scope['winery'].nunique():,}"),
])

# ---- Hero: clickable treemap of the next level down ----
child_col = next((k for k in PATH if not drill[k]), None)
node = "|".join(str(drill[k]) for k in PATH)              # widget keys change with the drill
if child_col:
    st.subheader(f"Where the volume and the quality sit, by {LEVEL_NAME[child_col]}")
    st.caption("Box size is the number of reviews, colour is average points. Click a box to drill the "
               "whole app into it; the breadcrumb above takes you back up.")
    kids = (scope[scope[child_col].notna()].groupby(child_col, observed=True)
            .agg(reviews=("points", "size"), avg_points=("points", "mean"),
                 median_price=("price", "median"))
            .sort_values("reviews", ascending=False).reset_index())
    if child_col == "winery":
        kids = kids[kids["reviews"] >= 3]
    if kids.empty:
        st.info("Nothing to break down here under the current filters.")
    else:
        fig = click_treemap(kids, child_col, hover_extra={"median_price": "$,.0f"}, height=480,
                            max_boxes=30 if child_col != "winery" else 40)
        sel = plot_click(fig, key=f"mm_tree_{node}")
        picked = next((p[0] for p in sel if p and p[0] in set(kids[child_col])), None)
        if picked:
            drill_to(**{child_col: picked})
        shown = min(len(kids), 30 if child_col != "winery" else 40)
        if len(kids) > shown:
            st.caption(f"Largest {shown} of {len(kids):,} shown; the rest are in the table.")
        show_data(kids.round(2), "Show me the data: treemap", "market_map_treemap.csv")

# ---- Variety bubbles: under-priced categories ----
st.subheader("Which grapes over-deliver for their price")
min_n = 100 if drill["country"] is None else (30 if drill["province"] is None else 10)
vb = mm.variety_bubbles(geo, min_reviews=min_n)
if len(vb) < 3:
    st.info("Too few varieties with enough priced reviews here; go up a level to compare grapes.")
else:
    best = vb.sort_values("value_gap", ascending=False).head(3)["variety"].tolist()
    where = drill["province"] or drill["country"] or "worldwide"
    st.caption(
        f"Each bubble is a grape with {min_n}+ priced reviews ({where}), sized by reviews. "
        "Above the dotted line (deep red) it scores more than its price tier predicts; below "
        f"(blue) it scores less. Best value here: {', '.join(best)}. Click a bubble to drill into that grape."
    )
    fig = charts.variety_bubbles(vb, highlight=best + [mm.MYTH_UNDERDOG, mm.MYTH_FAMOUS],
                                 selected=drill["variety"])
    sel = plot_click(fig, key=f"mm_bubbles_{node}_{drill['variety']}")
    picked = next((p[0] for p in sel if p and p[0] in set(vb["variety"])), None)
    if picked and picked != drill["variety"]:
        drill_to(variety=picked)
    show_data(vb.round(2), "Show me the data: varieties", "market_map_varieties.csv")

# ---- Vintage lines: which years to promote ----
st.subheader("Which vintages to promote")
vin_src = base if drill["variety"] is None else base[base["variety"] == drill["variety"]]
vin_countries = vin_src["country"].value_counts().index.tolist()
default_c = [drill["country"]] if drill["country"] in vin_countries else vin_countries[:3]
chosen = st.multiselect("Countries to compare (up to 4)", vin_countries, default=default_c,
                        max_selections=4, key=f"mm_vin_{drill['country']}_{drill['variety']}")
vl = mm.vintage_lines(vin_src, chosen)
if vl.empty:
    st.info("Not enough reviews per vintage (30+) for these countries.")
else:
    bv = mm.best_vintages(vl)
    notes = "; ".join(f"{c} " + ", ".join(str(v) for v in g["vintage"])
                      for c, g in bv.groupby("country", sort=False))
    what = f"{drill['variety']} " if drill["variety"] else ""
    st.caption(f"Average {what}score by vintage; the band is the middle half of scores. Years with "
               f"fewer than 30 reviews are hidden. Best three years: {notes}. "
               "Old vintages skew high: mostly cellar-worthy wines reviewed years later.")
    st.plotly_chart(charts.vintage_lines(vl, chosen), width="stretch", key="mm_vintage")
    show_data(vl.round(2), "Show me the data: vintages", "market_map_vintages.csv")

# ---- Layer: top wineries in the current scope (a click sets the shared winery level) ----
winery = drill["winery"]
scope_sig = f"{drill['country']}|{drill['province']}|{drill['variety']}"
title = "Top wineries"
if drill["variety"]:
    title += f" for {drill['variety']}"
if drill["country"]:
    title += f" in {drill['province'] or drill['country']}"
st.subheader(title)
min_w = 3 if (drill["variety"] or drill["province"]) else 5
tw = mm.top_wineries(scope, n=15, min_reviews=min_w)
if winery and winery not in set(tw["winery"]):      # keep the chosen winery visible
    tw = pd.concat([tw, mm.top_wineries(scope[scope["winery"] == winery], n=1, min_reviews=1)])
if tw.empty:
    st.info(f"No winery has {min_w}+ reviews here.")
else:
    st.caption(f"Wineries with {min_w}+ reviews, ranked by average points. Click a bar for the winery profile.")
    sel = plot_click(charts.winery_bars(tw, selected=winery), key=f"mm_wineries_{scope_sig}_{winery}")
    picked = next((p[0] for p in sel if p and p[0] in set(tw["winery"])), None)
    if picked and picked != winery:
        drill_to(winery=picked)

# ---- Layer: winery profile, then a single wine via the shared wine card ----
if winery:
    in_scope = scope[scope["winery"] == winery]
    if in_scope.empty:
        st.info(f"No {winery} wines match the current filters.")
        st.stop()
    prof = mm.winery_profile(scope, winery)
    hdr = st.columns([5, 1])
    hdr[0].subheader(f"Winery profile: {winery}")
    if hdr[1].button("Close profile", key="mm_close_winery", width="stretch"):
        drill_to(winery=None)
    kpi_row([
        ("Reviews", f"{prof['reviews']:,}"),
        ("Average points", f"{prof['avg_points']:.2f}"),
        ("Median price", money(prof["median_price"])),
        ("Main grape", prof["varieties"].index[0] if len(prof["varieties"]) else "n/a"),
    ])
    st.caption("Provinces: " + ", ".join(map(str, prof["provinces"])) + ". Select a wine to open its card.")
    wines_tbl = prof["wines"].reset_index(drop=True)
    ev = st.dataframe(
        wines_tbl, hide_index=True, width="stretch", on_select="rerun",
        selection_mode="single-row", key=f"mm_wines_{scope_sig}_{winery}",
        column_config={"wine_id": None, "title": "Wine", "variety": "Grape", "taster_name": "Critic",
                       "vintage": st.column_config.NumberColumn("Vintage", format="%d"),
                       "points": "Points",
                       "price": st.column_config.NumberColumn("Price", format="$%.0f")},
    )
    if ev and ev.selection.rows:
        drill_to(wine_id=int(wines_tbl.iloc[ev.selection.rows[0]]["wine_id"]))
