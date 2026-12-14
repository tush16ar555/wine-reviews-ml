"""Overview: the 60-second executive view of 119,928 Wine Enthusiast reviews.

Myth card, KPI row, world map (avg points or points per dollar) with click-to-drill
World > Country > Region / variety > wine, a "what explains a score" chart, and a carousel
of the app's eight myth cards linking to the page that proves each one.

Runs inside the shell (app/Home.py): the shell draws the sidebar filters, breadcrumb and the
single-wine card, so this page only sets drill state with drill_to().
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from lib import theme
from lib.data import apply_filters, filtered_wines, load_wines
from lib.pages.overview_data import (
    ISO3_TO_COUNTRY, METRICS, MYTHS, country_summary, group_summary, kpis, top_wines,
    variance_explained,
)
from lib.nav import BY_TITLE, go_to
from lib.state import drill_to, get_drill, get_filters
from lib.ui import kpi_row, money, myth_card, page_header, plot_click, show_data

POINTS_SCALE = theme.SEQUENTIAL
VALUE_SCALE = ["#FBF6E6", "#EFDDA0", theme.GOLD, "#8C6F12"]


@st.cache_data(show_spinner=False)
def _variance_explained() -> pd.DataFrame:
    return variance_explained(load_wines())


def _first(sel: list):
    """Drill value of the first clicked point (country ISO3 codes mapped back to names)."""
    if not sel:
        return None
    v = sel[0][0]
    return ISO3_TO_COUNTRY.get(v, v)


def _bar(g: pd.DataFrame, by: str, title: str):
    fig = px.bar(g, x="pts", y=by, orientation="h", custom_data=[by], color="ppd",
                 color_continuous_scale=VALUE_SCALE, title=title,
                 hover_data={"n": ":,", "price": ":$.0f", "ppd": ":.2f"},
                 labels={"pts": "Avg points", by: "", "ppd": "Pts per $", "n": "Reviews",
                         "price": "Median price"})
    lo = max(80.0, float(g["pts"].min()) - 1) if len(g) else 80.0
    fig.update_layout(height=430, xaxis_range=[lo, float(g["pts"].max()) + 0.5 if len(g) else 100])
    return fig


# ---------------------------------------------------------------------------
page_header("Everything you think about wine scores is half right", "executives and recruiters",
            "119,928 Wine Enthusiast reviews, 1999 to 2017. Click a country, region or grape to drill down; "
            "sidebar filters apply here and on every other page.")

ve = _variance_explained()
r2 = dict(zip(ve["factor"], ve["r2"]))
myth_card(
    "Price, the critic and the country decide a wine's score.",
    f"Country explains {r2['Country']:.0%} of the spread in scores and the critic {r2['Critic']:.0%}. "
    f"Price is the best single clue at {r2['Price (log)']:.0%}, but the words in the review, "
    f"with everything else, explain {r2['Model: words + all factors']:.0%}.",
    "Share of variance in points (R²) across all reviews; the model's R² is on a held-out 20% test set.",
)

everything = apply_filters(load_wines(), get_filters())   # sidebar filters only: the "vs all" baseline
wines = filtered_wines()                                   # + the selection (drill, critic focus)
drill = get_drill()

k = kpis(wines)
kpi_row([
    ("Reviews", f"{k['reviews']:,}"),
    ("Countries", k["countries"]),
    ("Named critics", k["critics"], "19 named critics; about 25k reviews carry no critic name"),
    ("Median price", money(k["median_price"])),
    ("92+ points for $25 or less", f"{k['bargains']:,}"),
])
st.divider()

# Layer 1: world -------------------------------------------------------------
if not drill.get("country"):
    left, right = st.columns([3, 1])
    metric_label = right.radio("Shade the map by", list(METRICS), key="ov_metric")
    min_n = right.slider("Minimum reviews per country", 10, 1000, 100, step=10, key="ov_min_n")
    col, nice, _ = METRICS[metric_label]
    cs = country_summary(wines, min_n)
    if cs.empty:
        left.info("No country has enough reviews under the current filters. Lower the minimum or clear filters.")
    else:
        fig = px.choropleth(
            cs, locations="iso3", color=col, hover_name="country", custom_data=["country"],
            hover_data={"iso3": False, "n": ":,", "pts": ":.1f", "price": ":$.0f", "ppd": ":.2f"},
            labels={"pts": "Avg points", "ppd": "Median pts per $", "price": "Median price", "n": "Reviews"},
            color_continuous_scale=POINTS_SCALE if col == "pts" else VALUE_SCALE,
        )
        fig.update_geos(showframe=False, showcoastlines=False, projection_type="natural earth",
                        bgcolor="rgba(0,0,0,0)")
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=440, coloraxis_colorbar_title=nice)
        with left:
            picked = _first(plot_click(fig, "ov_map"))
        if picked:
            drill_to(country=picked)

        flip = cs.assign(shift=cs["pts_rank"] - cs["ppd_rank"]).sort_values("shift", ascending=False)
        with right:
            st.markdown("**Biggest climbers on value**")
            for _, r in flip.head(3).iterrows():
                st.markdown(f"{r['country']}: #{r['pts_rank']} on points, #{r['ppd_rank']} per dollar")
            pick = st.selectbox("Or pick a country", [""] + cs["country"].tolist(), key="ov_pick")
            if pick:
                del st.session_state["ov_pick"]
                drill_to(country=pick)

    st.subheader("What actually explains a wine's score")
    vfig = px.bar(ve, x="r2", y="factor", orientation="h", color="kind", text="r2",
                  color_discrete_map={"Single factor": theme.MUTED, "Full model": theme.WINE},
                  labels={"r2": "Share of score variance explained (R²)", "factor": "", "kind": ""})
    vfig.update_traces(texttemplate="%{text:.0%}", textposition="outside", cliponaxis=False)
    vfig.update_layout(height=300, xaxis_tickformat=".0%", xaxis_range=[0, 1])
    st.plotly_chart(vfig, width="stretch", key="ov_ve")
    st.caption("Each grey bar is one factor on its own. Country and critic barely move the score; "
               "what the critic writes about the wine is what the model reads to get to 80%.")
    if not cs.empty:
        show_data(cs.drop(columns=["iso3"]).rename(columns={"pts": "avg_points", "ppd": "median_pts_per_$",
                                                            "price": "median_price"}),
                  filename="overview_countries.csv")

# Layers 2 and 3: country, then region or variety -------------------------------
else:
    sub = wines
    kk, k_all = k, kpis(everything)
    if not pd.isna(kk["avg_points"]):
        st.caption(f"Average here: **{kk['avg_points']:.1f} points**, {kk['avg_points'] - k_all['avg_points']:+.1f} "
                   f"vs all {k_all['reviews']:,} wines under the current filters.")

    if sub.empty:
        st.info("No wines here under the current filters.")
    else:
        a, b = st.columns(2)
        if not drill.get("province"):
            g = group_summary(sub, "province")
            with a:
                if v := _first(plot_click(_bar(g, "province", "Regions"), "ov_regions")):
                    drill_to(province=v)
        else:
            g = group_summary(sub, "region_1")
            with a:
                st.plotly_chart(_bar(g, "region_1", "Sub-regions"), width="stretch", key="ov_subregions")
        if not drill.get("variety"):
            gv = group_summary(sub, "variety")
            with b:
                if v := _first(plot_click(_bar(gv, "variety", "Grape varieties"), "ov_varieties")):
                    drill_to(variety=v)
        else:
            with b:
                st.markdown(f"**{drill['variety']}** in {drill.get('province') or drill['country']}")
                st.write(f"{kk['reviews']:,} reviews, average {kk['avg_points']:.1f} points, "
                         f"median {money(kk['median_price'])}.")
        st.caption("Bars show the 15 largest groups with at least 20 reviews; colour is median points per dollar.")

        # Layer 4 entry: top wines; a row click opens the shared wine card.
        st.subheader("Top-rated wines here")
        tw = top_wines(sub)
        ev = st.dataframe(
            tw.drop(columns=["wine_id"]), hide_index=True, width="stretch",
            on_select="rerun", selection_mode="single-row", key="ov_wines",
            column_config={"price": st.column_config.NumberColumn("Price", format="$%.0f"),
                           "points_per_dollar": st.column_config.NumberColumn("Pts per $", format="%.2f"),
                           "taster_name": "Critic"},
        )
        if ev and ev.selection.rows:
            drill_to(wine_id=int(tw.iloc[ev.selection.rows[0]]["wine_id"]))
        show_data(tw, filename="overview_top_wines.csv")

# Myth carousel ------------------------------------------------------------------
st.divider()
st.subheader("Eight things the data says about wine")
i = st.session_state.get("ov_myth", 0) % len(MYTHS)
expect, says, page = MYTHS[i]
myth_card(expect, says, f"{i + 1} of {len(MYTHS)} · proof on the {page} page")
p, n, link = st.columns([1, 1, 4])
if p.button("← Previous", key="ov_prev", width="stretch"):
    st.session_state["ov_myth"] = i - 1
    st.rerun()
if n.button("Next →", key="ov_next", width="stretch"):
    st.session_state["ov_myth"] = i + 1
    st.rerun()
if link.button(f"{BY_TITLE[page].icon} See the proof on {page} →", key="ov_proof", type="primary"):
    go_to(page)
