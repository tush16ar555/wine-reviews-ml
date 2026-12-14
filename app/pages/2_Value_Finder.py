"""Value Finder (buyers, retail, sommeliers): where great wine is cheap.

Myth card, then a budget / minimum-score "sweet spot" on a price-vs-points scatter,
the price-per-point curve, value rankings that drill World > country > province > variety,
and a bargain list ranked by the price model's fair price. Any wine opens the shared
wine card (Home.py) via drill_to(wine_id=...).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from lib import theme
from lib.data import filtered_wines, load_fair, load_wines
from lib.pages.value_finder_data import (
    BARGAIN_POINTS, BARGAIN_PRICE, FACT, MYTH, attach_fair, bargain_table, count_bargains,
    in_sweet_spot, next_level, price_curve, scatter_frame, value_ranking,
)
from lib.state import drill_to, get_drill
from lib.ui import kpi_row, myth_card, page_header, plot_click, show_data

LEVEL_LABEL = {"country": "country", "province": "region", "variety": "grape variety"}


# A click on the price curve sets the minimum score. Widget state can only be changed
# before the widget is drawn, so the click is parked in vf_pending_minpts and applied here.
if "vf_pending_minpts" in st.session_state:
    st.session_state["vf_minpts"] = st.session_state.pop("vf_pending_minpts")
st.session_state.setdefault("vf_budget", BARGAIN_PRICE)
st.session_state.setdefault("vf_minpts", BARGAIN_POINTS)

page_header("Value Finder", "buyers, retail and sommeliers",
            "Set a budget and a minimum score, then find where the bargains cluster and which wines "
            "the price model thinks are worth far more than they cost.")
myth_card(MYTH, FACT + ". Past 92 points every extra point gets dearer, and past 96 it gets much dearer.",
          "Wine Enthusiast reviews, 119,928 wines (111,537 with a price).")

df = attach_fair(filtered_wines(), load_fair())
drill = get_drill()

# --- sweet-spot controls ---------------------------------------------------
c1, c2, c3 = st.columns([2, 2, 2])
budget = c1.slider("Budget: at most ($)", 5, 200, step=1, key="vf_budget")
min_pts = c2.slider("Minimum score", 80, 100, key="vf_minpts")
sort_label = c3.radio("Rank bargains by",
                      ["Model's fair price vs price", "Points per dollar", "Score"],
                      key="vf_sort", horizontal=False)
SORT = {"Model's fair price vs price": "value_ratio", "Points per dollar": "points_per_dollar",
        "Score": "points"}[sort_label]

priced = df[df["price"].notna()]
hit = priced[in_sweet_spot(priced, budget, min_pts)]
under = int((hit["value_ratio"] >= 1.5).sum())
kpi_row([
    ("Wines in your sweet spot", f"{len(hit):,}", f"{min_pts}+ points at ${budget} or less, within the current filters"),
    ("Share of priced wines", f"{len(hit) / max(len(priced), 1):.1%}"),
    ("Their median price", f"${hit['price'].median():,.0f}" if len(hit) else "n/a"),
    ("Model says worth 1.5x+", f"{under:,}",
     "Sweet-spot wines whose model fair price is at least 1.5 times what they cost"),
])

if priced.empty:
    st.info("No priced wines match the current filters. Widen the filters in the sidebar.")
    st.stop()

# --- hero: price vs points scatter -----------------------------------------
st.subheader("Price against score, one dot per wine")
st.caption("Gold dots sit in your sweet spot. Click a dot to open the wine; "
           "box or lasso a group to list those wines below.")
sc = scatter_frame(priced, budget, min_pts)
fig = px.scatter(
    sc, x="price", y="points_jit", color="zone", log_x=True, render_mode="webgl",
    color_discrete_map={"Sweet spot": theme.GOLD, "Other wines": theme.MUTED},
    category_orders={"zone": ["Sweet spot", "Other wines"]},
    custom_data=["wine_id", "title", "points", "price"], opacity=0.55,
    labels={"price": "Price (USD, log scale)", "points_jit": "Points", "zone": ""},
)
fig.update_traces(marker=dict(size=5),
                  hovertemplate="%{customdata[1]}<br>%{customdata[2]} pts · $%{customdata[3]:,.0f}<extra></extra>")
x0 = max(float(priced["price"].min()), 1.0)
fig.add_shape(type="rect", x0=x0, x1=budget, y0=min_pts - 0.5, y1=100.5, xref="x", yref="y",
              fillcolor=theme.GOLD, opacity=0.12, line=dict(color=theme.GOLD, width=1), layer="below")
fig.add_annotation(x=0, xref="paper", xanchor="left", y=100.4, yanchor="top", showarrow=False,
                   text=f"<b>Sweet spot</b>: {min_pts}+ pts, ≤ ${budget}", font=dict(color=theme.WINE))
fig.update_layout(height=480, legend=dict(orientation="h", y=1.08, x=1, xanchor="right"),
                  yaxis=dict(range=[79.4, 100.6], dtick=2),
                  xaxis=dict(tickvals=[5, 10, 20, 50, 100, 200, 500, 1000, 3000], tickprefix="$"))
sel = plot_click(fig, "vf_scatter")
lasso_ids = []
if len(sel) == 1:
    drill_to(wine_id=int(sel[0][0]))
elif len(sel) > 1:
    lasso_ids = [int(s[0]) for s in sel]

# --- price per point curve ---------------------------------------------------
left, right = st.columns([3, 2])
with left:
    st.subheader("What each extra point costs")
    st.caption("Median price at each score, with the middle half of prices shaded. "
               "Click a score to make it your minimum.")
    pc = price_curve(priced)
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=pc["points"], y=pc["p75"], mode="lines", line=dict(width=0),
                              hoverinfo="skip", showlegend=False))
    fig2.add_trace(go.Scatter(x=pc["points"], y=pc["p25"], mode="lines", line=dict(width=0),
                              fill="tonexty", fillcolor="rgba(123,30,58,0.12)", hoverinfo="skip",
                              showlegend=False))
    colors = [theme.GOLD if p in (92, 96) else theme.WINE for p in pc["points"]]
    fig2.add_trace(go.Scatter(
        x=pc["points"], y=pc["median_price"], mode="lines+markers", name="Median price",
        line=dict(color=theme.WINE, width=2.5), marker=dict(size=9, color=colors),
        customdata=pc[["points", "n", "step_pct"]].to_numpy().tolist(),  # plain lists: numeric numpy arrays come back as encoded dicts
        hovertemplate="%{x} pts: median $%{y:,.0f}<br>%{customdata[1]:,} wines"
                      "<br>+%{customdata[2]:.0f}% vs one point lower<extra></extra>"))
    for p, txt in [(92, "92: the bend"), (96, "96: the second bend")]:
        r = pc[pc["points"] == p]
        if not r.empty:
            # on a log axis, annotation y is given in log10 units
            fig2.add_annotation(x=p, y=float(np.log10(r["median_price"].iloc[0])), text=txt, ax=-50, ay=-40,
                                font=dict(color=theme.WINE), arrowcolor=theme.GOLD)
    fig2.update_layout(height=380, showlegend=False,
                       yaxis=dict(type="log", title="Median price (USD, log)", tickprefix="$",
                                  tickvals=[10, 20, 50, 100, 200, 500, 1000]),
                       xaxis=dict(title="Points", dtick=2))
    sel2 = plot_click(fig2, "vf_curve")
    if sel2:
        clicked = int(sel2[0][0])
        if clicked != min_pts:
            st.session_state["vf_pending_minpts"] = clicked
            st.rerun()
with right:
    st.subheader("Price by score band")
    rows = []
    for p in (88, 92, 96, 100):
        v = pc.loc[pc["points"] == p, "median_price"]
        if len(v):
            rows.append((f"{p} points", f"${float(v.iloc[0]):,.0f}", "Median price at this score"))
    if rows:
        kpi_row(rows[:2])
        if rows[2:]:
            kpi_row(rows[2:])
    st.caption("In the full data the median price doubles from 88 to 92 points ($24 to $45), "
               "then rises 3.7 times from 96 to 100 ($97 to $359).")
    show_data(pc, "Price per score table", "price_per_point.csv")

# --- value rankings that drill -----------------------------------------------
level = next_level(drill)
if level:
    where = " · ".join(x for x in (drill.get("variety"), drill.get("province") or drill.get("country")) if x) \
        or "the world"
    st.subheader(f"Best value by {LEVEL_LABEL[level]} in {where}")
    st.caption("Ranked by median points per dollar (at least 30 priced wines). "
               "Gold bars hold the most sweet-spot wines. Click a bar to drill in.")
    rk = value_ranking(priced, level, budget, min_pts)
    if rk.empty:
        st.info("Too few priced wines at this level to rank.")
    else:
        rk_plot = rk.iloc[::-1]
        top_hits = rk["sweet_spot"].nlargest(3)
        bar_colors = [theme.GOLD if (i in top_hits.index and v > 0) else theme.WINE
                      for i, v in zip(rk_plot.index, rk_plot["sweet_spot"])]
        fig3 = go.Figure(go.Bar(
            x=rk_plot["ppd"], y=rk_plot[level], orientation="h", marker_color=bar_colors,
            customdata=rk_plot[[level, "n", "avg_points", "median_price", "sweet_spot"]].to_numpy().tolist(),
            hovertemplate="<b>%{customdata[0]}</b><br>%{x:.2f} points per $<br>%{customdata[1]:,} wines, "
                          "avg %{customdata[2]:.1f} pts, median $%{customdata[3]:,.0f}"
                          "<br>%{customdata[4]:,} in your sweet spot<extra></extra>"))
        fig3.update_layout(height=max(300, 28 * len(rk_plot) + 60), xaxis_title="Median points per dollar",
                           yaxis_title=None)
        sel3 = plot_click(fig3, f"vf_rank_{level}")
        if sel3:
            drill_to(**{level: sel3[0][0]})
        show_data(rk, f"Value ranking by {LEVEL_LABEL[level]}", f"value_by_{level}.csv")

# --- bargain list --------------------------------------------------------------
if lasso_ids:
    st.subheader(f"Your selection: {len(lasso_ids):,} wines")
    pool = priced[priced["wine_id"].isin(lasso_ids)]
    table = bargain_table(pool, budget=float(pool["price"].max()), min_points=0, n=200, sort=SORT)
else:
    scope = drill.get("winery") or drill.get("variety") or drill.get("province") or drill.get("country") or "all countries"
    st.subheader(f"Top bargains in {scope}")
    table = bargain_table(priced, budget, min_pts, n=50, sort=SORT)
st.caption("Fair price is what the price model expects for the wine's score, origin, grape, critic and "
           "tasting note. 'Unseen' marks wines held out of the model's training, whose fair price is the "
           "more honest test. Select a row to open the wine.")
if table.empty:
    st.info("No wines in the sweet spot. Raise the budget or lower the minimum score.")
else:
    order = ["title", "points", "price", "fair_price", "value_ratio", "unseen", "variety", "country",
             "province", "points_per_dollar"]
    view = table.assign(unseen=table["held_out"])[order]
    top_ratio = view["value_ratio"].max(skipna=True)
    ev = st.dataframe(
        view, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
        key="vf_bargains",
        column_config={
            "title": st.column_config.TextColumn("Wine", width="medium"),
            "variety": "Variety", "country": "Country", "province": "Region",
            "points": st.column_config.NumberColumn("Points", format="%d"),
            "price": st.column_config.NumberColumn("Price", format="$%.0f"),
            "fair_price": st.column_config.NumberColumn("Fair price", format="$%.0f"),
            "value_ratio": st.column_config.ProgressColumn(
                "Fair ÷ price", format="%.2fx", min_value=0.0,
                max_value=float(max(3.0, top_ratio if pd.notna(top_ratio) else 3.0))),
            "unseen": st.column_config.CheckboxColumn("Unseen", help="Held out of the price model's training"),
            "points_per_dollar": st.column_config.NumberColumn("Pts per $", format="%.2f"),
        },
    )
    if ev and ev.selection.rows:
        drill_to(wine_id=int(table.iloc[ev.selection.rows[0]]["wine_id"]))
    show_data(table, "Bargain list", "bargains.csv")

full_bargains = count_bargains(load_wines())
st.caption(f"Across all reviews, {full_bargains:,} wines score {BARGAIN_POINTS}+ at ${BARGAIN_PRICE} or less. "
           "The price model's median error is 18% on held-out wines and it is weak above $150, "
           "so treat a fair price as a guide, not a quote.")
