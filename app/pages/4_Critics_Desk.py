"""Critics' Desk (editorial, media): how much does a score depend on who gave it?

Myth card, the 89-to-90 jump per critic, a critic x country grid on shared turf,
review length against score, a critic > country > best/worst reviews drill, and a
critic-adjusted ranking that removes each critic's lean.

Drill: clicking a critic sets the app-wide critic focus (drill key `critic`, shown in the
breadcrumb; other pages then show that critic's reviews); clicking a country uses the shared
drill (country); clicking a review opens the shared wine card.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from lib import theme
from lib.data import critic_lean, filtered_wines, load_wines
from lib.pages import critics_data as cd
from lib.state import drill_to, get_drill
from lib.ui import kpi_row, myth_card, page_header, plot_click, show_data


@st.cache_data(show_spinner=False)
def _myth() -> dict:
    return cd.myth_numbers(load_wines())


def _first(clicked: list) -> list | None:
    """First selected point's customdata (plot_click already reports each selection once)."""
    return clicked[0] if clicked else None


def _set_critic(name: str | None) -> None:
    """Make `name` the app-wide critic focus (no-op if it already is)."""
    if name and name != get_drill()["critic"]:
        drill_to(critic=name)


# --------------------------------------------------------------------------- header + myth
page_header("Critics' Desk", "editorial and media",
            "The same wine can land a point or two apart depending on who tastes it. "
            "Click any critic, country or review to go a layer deeper.")
m = _myth()
myth_card(
    "A point is a point, whoever gives it",
    f"In France alone, critic averages run from {m['france_low']:.1f} to {m['france_high']:.1f}. "
    f"And 90 is handed out {m['n90']:,} times against {m['n89']:,} for 89; "
    f"Virginie Boone gives 90 {m['boone_ratio']:.1f}x as often as 89.",
    f"Critics with 100+ French reviews ({m['france_low_critic']} lowest, "
    f"{m['france_high_critic']} highest). All 119,928 reviews.",
)

df = filtered_wines(ignore=("critic",))      # every critic, so they can be compared
lean = critic_lean()
summary = cd.critic_summary(df, lean)
big = summary[summary["reviews"] >= cd.MIN_REVIEWS]

if summary.empty:
    st.info("No reviews by a named critic match the current filters. Clear a filter to see the critics.")
    st.stop()

# page critic: the app-wide critic focus, else the busiest critic in view (shown, not set)
focus = get_drill()["critic"]
critic = focus if focus in set(summary["critic"]) else summary["critic"].iloc[0]
if focus and focus != critic:
    st.info(f"{focus} has no reviews under the current filters; showing {critic}.")
crow = summary.set_index("critic").loc[critic]

named_df = cd.named(df)
n89_all = int((named_df["points"] == 89).sum())
all_ratio = f"{(named_df['points'] == 90).sum() / n89_all:.2f}x" if n89_all else "n/a"
kpi_row([
    ("Named critics", f"{len(summary)}", "Reviews with no critic are left out of critic charts"),
    ("Reviews by a named critic", f"{len(named_df):,}"),
    ("90s per 89, all critics", all_ratio, "1.0x would mean no jump at the 90 line"),
    (f"{critic}: avg points", f"{crow['avg_points']:.1f}"),
])

sel = st.selectbox("Critic", summary["critic"].tolist(), index=summary["critic"].tolist().index(critic),
                   help="Or click a critic in any chart. Sets the critic focus for every page.")
if sel != critic:
    _set_critic(sel)

# --------------------------------------------------------------------------- hero: the 90 jump
st.subheader("The 90-point line")
st.caption("A smooth 100-point scale would give about as many 90s as 89s. Most critics don't.")
left, right = st.columns([3, 2])

with right:
    jump = big.dropna(subset=["ratio_90_89"]).sort_values("ratio_90_89")
    colors = [theme.GOLD if c == critic else theme.WINE for c in jump["critic"]]
    fig = go.Figure(go.Bar(
        x=jump["ratio_90_89"], y=jump["critic"], orientation="h",
        marker_color=colors, customdata=jump[["critic", "n90", "n89"]].to_numpy(),
        hovertemplate="%{y}: %{customdata[1]:,} 90s vs %{customdata[2]:,} 89s<br>%{x:.2f}x<extra></extra>",
    ))
    fig.add_vline(x=1, line_dash="dot", line_color=theme.MUTED,
                  annotation_text="no jump", annotation_position="top")
    fig.update_layout(title="90s awarded per 89 (click a critic)", height=max(320, 26 * len(jump)),
                      xaxis_title="ratio", yaxis_title=None, showlegend=False)
    hit = _first(plot_click(fig, "cd_jump"))
    if hit:
        _set_critic(hit[0])
    st.caption(f"Critics with {cd.MIN_REVIEWS}+ reviews in the current filters.")

with left:
    mine = cd.score_distribution(df, critic)
    everyone = cd.score_distribution(named_df, None)
    bar_colors = [theme.GOLD if p in (89, 90) else theme.WINE for p in mine["points"]]
    fig = go.Figure()
    fig.add_bar(x=mine["points"], y=mine["share"], name=critic, marker_color=bar_colors,
                customdata=mine["reviews"], hovertemplate="%{x} points: %{customdata:,} reviews (%{y:.1%})<extra></extra>")
    fig.add_scatter(x=everyone["points"], y=everyone["share"], name="All named critics",
                    mode="lines+markers", line=dict(color=theme.INK, width=2), marker=dict(size=5),
                    hovertemplate="%{x} points: %{y:.1%} of all critics' reviews<extra></extra>")
    ratio = crow["ratio_90_89"]
    title = f"{critic}: share of reviews at each score"
    if pd.notna(ratio):
        title += f" (90 given {ratio:.1f}x as often as 89)"
    fig.update_layout(title=title, height=420, yaxis_tickformat=".0%", xaxis_title="points",
                      yaxis_title=None, xaxis=dict(dtick=1), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch", key="cd_dist")
    show_data(mine.assign(critic=critic), "Show me the data: score distribution", "critic_scores.csv")

# --------------------------------------------------------------------------- critic x country
st.subheader("Same turf, different palates")
st.caption("Average points per critic in each country, coloured by how far it sits from everyone's "
           f"average there. Cells need {cd.MIN_CELL}+ reviews. Click a cell to drill into that critic and country.")
# the grid ignores the country drill so the comparison across countries stays visible
grid_src = filtered_wines(ignore=("critic", "country", "province", "winery"))
grid = cd.critic_country_grid(grid_src)
if grid.empty:
    st.info("Not enough overlapping reviews for the grid under these filters.")
else:
    spread = cd.country_spread(grid)
    top_c = grid.groupby("country")["reviews"].sum().nlargest(14).index
    g = grid[grid["country"].isin(top_c)]
    c_order = g.groupby("country")["reviews"].sum().sort_values(ascending=False).index.tolist()
    t_order = g.groupby("critic")["reviews"].sum().sort_values().index.tolist()
    lim = max(1.0, float(g["vs_country"].abs().max()))
    drill_country = get_drill().get("country")
    fig = go.Figure(go.Scatter(
        x=g["country"], y=g["critic"], mode="markers+text",
        text=g["avg_points"].round(1), textfont=dict(size=10, color=theme.INK),
        marker=dict(symbol="square", size=34, color=g["vs_country"], colorscale=[[i / (len(theme.DIVERGING) - 1), c] for i, c in enumerate(theme.DIVERGING)],
                    cmin=-lim, cmax=lim, line=dict(
                        color=[theme.GOLD if (c == critic or k == drill_country) else "white"
                               for c, k in zip(g["critic"], g["country"])], width=2),
                    colorbar=dict(title="vs country avg")),
        customdata=g[["critic", "country", "reviews", "vs_country"]].to_numpy(),
        hovertemplate="%{y} in %{x}: %{text} avg over %{customdata[2]:,} reviews"
                      "<br>%{customdata[3]:+.2f} vs all critics there<extra></extra>",
    ))
    fig.update_layout(height=max(320, 40 * len(t_order) + 120), xaxis_title=None, yaxis_title=None,
                      xaxis=dict(categoryorder="array", categoryarray=c_order, side="top"),
                      yaxis=dict(categoryorder="array", categoryarray=[t for t in t_order]))
    hit = _first(plot_click(fig, "cd_grid"))
    if hit:
        drill_to(critic=hit[0], country=hit[1])
    if not spread.empty:
        s0 = spread.iloc[0]
        st.caption(f"Widest gap: {s0['country']}, where {int(s0['critics'])} critics' averages run from "
                   f"{s0['low']:.1f} to {s0['high']:.1f} ({s0['gap']:.1f} points).")
    show_data(grid.round(2), "Show me the data: critic x country", "critic_country.csv")

# --------------------------------------------------------------------------- words vs points
st.subheader("Who writes more about the wines they love")
wpp = cd.words_per_point(df)
a, b = st.columns([3, 2])
with a:
    shown = list(dict.fromkeys([critic] + big["critic"].head(5).tolist()))
    wb = cd.words_by_points(df, shown)
    fig = px.line(wb.assign(critic=wb["critic"]), x="points", y="median_words", color="critic",
                  markers=True, custom_data=["critic"],
                  labels={"median_words": "median words in review", "points": "points"})
    for tr in fig.data:
        if tr.name != critic:
            tr.update(opacity=0.45, line_width=1.5)
        else:
            tr.update(line_width=4, line_color=theme.WINE)
    fig.update_layout(title=f"Review length by score: {critic} vs the five busiest critics",
                      height=420, legend=dict(orientation="h", y=-0.2, title=None))
    st.plotly_chart(fig, width="stretch", key="cd_words")
with b:
    if wpp.empty:
        st.info("Not enough reviews per critic under these filters.")
    else:
        w = wpp.sort_values("words_per_point")
        fig = go.Figure(go.Bar(
            x=w["words_per_point"], y=w["critic"], orientation="h",
            marker_color=[theme.GOLD if c == critic else theme.WINE for c in w["critic"]],
            customdata=w[["critic", "r", "reviews"]].to_numpy(),
            hovertemplate="%{y}: +%{x:.1f} words per point (r = %{customdata[1]:.2f}, "
                          "%{customdata[2]:,} reviews)<extra></extra>"))
        fig.update_layout(title="Extra words per extra point (click a critic)",
                          height=max(320, 26 * len(w)), xaxis_title="words per point", yaxis_title=None)
        hit = _first(plot_click(fig, "cd_wpp"))
        if hit:
            _set_critic(hit[0])
if not wpp.empty:
    top = wpp.iloc[0]
    st.caption(f"{top['critic']} adds {top['words_per_point']:.1f} words for every extra point "
               f"(r = {top['r']:.2f}); {wpp.iloc[-1]['critic']} adds "
               f"{wpp.iloc[-1]['words_per_point']:.1f}.")
    show_data(wpp.round(3), "Show me the data: words per point", "words_per_point.csv")

# --------------------------------------------------------------------------- drill: critic > country > reviews
st.subheader(f"Inside {critic}'s notebook")
countries = cd.critic_countries(df, critic).head(15)
drill_country = get_drill().get("country")
cc, rv = st.columns([1, 2])
with cc:
    fig = go.Figure(go.Bar(
        x=countries["reviews"], y=countries["country"], orientation="h",
        marker_color=[theme.GOLD if c == drill_country else theme.WINE for c in countries["country"]],
        customdata=countries[["country", "avg_points"]].to_numpy(),
        hovertemplate="%{y}: %{x:,} reviews, avg %{customdata[1]:.1f}<extra></extra>"))
    fig.update_layout(title="Countries covered (click to drill)", height=max(260, 28 * len(countries) + 80),
                      yaxis=dict(autorange="reversed"), xaxis_title="reviews", yaxis_title=None)
    hit = _first(plot_click(fig, "cd_countries"))
    if hit and hit[0] != drill_country:
        drill_to(country=hit[0])
with rv:
    hi, lo = cd.extremes(df, critic, drill_country)
    where = f" in {drill_country}" if drill_country else ""
    cols = ["title", "points", "price"]
    for label, tab, key in [(f"Highest-scored{where}", hi, "cd_hi"), (f"Lowest-scored{where}", lo, "cd_lo")]:
        st.markdown(f"**{label}** (pick a row to open the wine)")
        ev = st.dataframe(tab[cols], hide_index=True, width="stretch", on_select="rerun",
                          selection_mode="single-row", key=key,
                          column_config={"title": st.column_config.TextColumn(width="large"),
                                         "price": st.column_config.NumberColumn(format="$%.0f")})
        if ev and ev.selection.rows:
            drill_to(wine_id=int(tab.iloc[ev.selection.rows[0]]["wine_id"]))

# --------------------------------------------------------------------------- critic-adjusted score
st.subheader("Critic-adjusted score")
st.caption("Each critic's lean is how far their scores sit from the average for the same country and grape, "
           "shrunk toward zero for critics with few reviews. Subtract it and re-rank.")
adj = cd.add_adjusted(df, lean)
use_adj = st.toggle("Rank by critic-adjusted score", value=True, key="cd_adjusted")

shift = cd.top_n_shift(adj, 100)
rounded = adj["adj_points"].round()
gain = int(((adj["points"] < 90) & (rounded >= 90)).sum())
lose = int(((adj["points"] >= 90) & (rounded < 90)).sum())
kpi_row([
    ("New wines in the top 100", f"{shift['newcomers']}",
     f"Raw ties at the cut-off ({shift['raw_cut']}+ points, {shift['raw_pool']} wines) all count as the raw top 100"),
    ("Gain a 90+ badge", f"{gain:,}", "Under 90 raw, 90 or more once the critic's lean is removed (rounded)"),
    ("Lose a 90+ badge", f"{lose:,}", "90 or more raw, under 90 once the critic's lean is removed (rounded)"),
    (f"{critic}'s lean", f"{lean.get(critic, 0):+.2f} pts"),
])
max_lean = float(big["lean"].abs().max()) if not big.empty else 0.0
if shift["newcomers"] == 0:
    st.caption(f"The top doesn't move: the biggest lean among these critics is {max_lean:.1f} points, and the "
               f"top 100 sits inside a tie of {shift['raw_pool']} wines at {shift['raw_cut']}+. Lean matters at the "
               "90-point line, where a fraction of a point decides the badge.")
else:
    st.caption(f"{shift['newcomers']} of the top 100 change once lean is removed (biggest lean here: "
               f"{max_lean:.1f} points).")

lc, tc = st.columns([1, 2])
with lc:
    lb = big.sort_values("lean")
    fig = go.Figure(go.Bar(
        x=lb["lean"], y=lb["critic"], orientation="h", customdata=lb[["critic"]].to_numpy(),
        marker_color=[theme.GOLD if c == critic else (theme.WINE if v > 0 else theme.DIVERGING[0])
                      for c, v in zip(lb["critic"], lb["lean"])],
        hovertemplate="%{y}: %{x:+.2f} points vs peers on the same country and grape<extra></extra>"))
    fig.update_layout(title="Critic lean (click a critic)", height=max(320, 26 * len(lb)),
                      xaxis_title="points above / below peers", yaxis_title=None)
    hit = _first(plot_click(fig, "cd_lean"))
    if hit:
        _set_critic(hit[0])
with tc:
    order = ["adj_points", "points"] if use_adj else ["points", "adj_points"]
    top = adj.sort_values(order, ascending=False).head(25).copy()
    top["critic"] = top["taster_name"]
    top["adj_points"] = top["adj_points"].round(2)
    tcols = ["title", "critic", "points", "adj_points"]
    st.markdown(f"**Top 25 by {'critic-adjusted' if use_adj else 'raw'} score** (pick a row to open the wine)")
    ev = st.dataframe(top[tcols], hide_index=True, width="stretch", on_select="rerun",
                      selection_mode="single-row", key="cd_top",
                      column_config={"title": st.column_config.TextColumn(width="medium"),
                                     "adj_points": st.column_config.NumberColumn("adjusted")})
    if ev and ev.selection.rows:
        drill_to(wine_id=int(top.iloc[ev.selection.rows[0]]["wine_id"]))
show_data(summary.assign(critic=summary["critic"]).round(3),
          "Show me the data: critic summary", "critics.csv")
