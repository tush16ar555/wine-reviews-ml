"""Data Lab: the three models running live, their honest results, and notes on the data.

For data scientists and hiring managers. Sections:
  1. Score my note: paste a tasting note -> predicted points, fair price, top-3 grapes, similar wines.
  2. Model results: baselines ladder, error by price band, per-grape F1 and the confusion matrix.
  3. Grape fingerprints: the words the variety classifier ties to each grape.
  4. Data notes: cleaning, missing values, how the older 150k scrape overlaps, licence.

Model-results tables are precomputed by app/lib/pages/datalab_build.py (re-scoring 24k test rows
live would take too long on free hosting).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from lib import theme
from lib.data import filtered_wines, load_wines
from lib.models import load_recommender, model_card, predict_points, predict_price, predict_variety
from lib.pages import datalab_data as lab
from lib.state import drill_to
from lib.ui import kpi_row, myth_card, page_header, show_data

NOTE_KEY = "dl_note"

page_header("Data Lab", "data scientists and hiring managers",
            "What a model can read from a tasting note, how well it does, and where it fails.")

if not lab.available():
    st.error("Model-results files are missing. Run `python app/lib/pages/datalab_build.py` once.")
    st.stop()

S = lab.stats()
pc, vc = model_card("points"), model_card("variety")
myth_card(
    "You need the price to predict a wine's score",
    f"Word count alone correlates with points at r = {S['data']['r_words_points']:.2f}, close to log price "
    f"(r = {S['data']['r_logprice_points']:.2f}). Reading the words as well, the model lands within "
    f"{pc['test_metrics']['MAE']:.2f} points on average.",
    f"Held-out test set of {pc['test_rows']:,} reviews; correlations on all {S['data']['clean_rows']:,}.",
)

tab_demo, tab_results, tab_fp, tab_notes = st.tabs(
    ["Score my note", "Model results", "Grape fingerprints", "Data notes"])


# ---------------------------------------------------------------------------
# 1. Score my note
# ---------------------------------------------------------------------------
def _use_real_review() -> None:
    """Fill the form with a random review from the points model's test split, from the current
    filters when any match, so the visitor can check the model against the critic."""
    held_out = lab.table("points_eval")["wine_id"]
    df = filtered_wines()
    df = df[df["wine_id"].isin(held_out)]
    if df.empty:
        df = load_wines()
        df = df[df["wine_id"].isin(held_out)]
    w = df.sample(1).iloc[0]
    st.session_state[NOTE_KEY] = w["description"]
    st.session_state["dl_real"] = int(w["wine_id"])
    st.session_state["dl_country"] = w["country"] if isinstance(w["country"], str) else "Unknown"
    st.session_state["dl_has_price"] = bool(pd.notna(w["price"]))
    if pd.notna(w["price"]):
        st.session_state["dl_price"] = float(w["price"])


def _reset_note() -> None:
    st.session_state[NOTE_KEY] = lab.DEFAULT_NOTE
    st.session_state.pop("dl_real", None)


def _note_edited() -> None:
    st.session_state.pop("dl_real", None)


with tab_demo:
    st.session_state.setdefault(NOTE_KEY, lab.DEFAULT_NOTE)
    st.session_state.setdefault("dl_country", "US")
    st.session_state.setdefault("dl_has_price", True)
    st.session_state.setdefault("dl_price", 40.0)
    st.markdown("Paste any tasting note. Three models read it: **points** and **price** "
                "(LightGBM on the words plus origin) and **grape** (a linear SVM that never sees grape names).")
    left, right = st.columns([3, 2], gap="large")
    with left:
        note = st.text_area("Tasting note", key=NOTE_KEY, height=150, on_change=_note_edited)
        b1, b2, _ = st.columns([1.3, 1, 2])
        b1.button("Try a real review", on_click=_use_real_review,
                  help="A random review the points model never trained on, from the current filters")
        b2.button("Reset", on_click=_reset_note)
    with right:
        countries = ["Unknown"] + sorted(load_wines()["country"].dropna().unique())
        country = st.selectbox("Country", countries, key="dl_country")
        has_price = st.toggle("I know the price", key="dl_has_price")
        price = st.number_input("Price ($)", 4.0, 3300.0, step=1.0, key="dl_price", disabled=not has_price)

    words = len(note.split())
    if words < 5:
        st.info("Write at least a sentence (5+ words) to score it.")
    else:
        guesses = predict_variety(note, top=3)
        row = pd.DataFrame([{"description": note, "country": None if country == "Unknown" else country,
                             "variety": guesses[0][0], "price": price if has_price else np.nan}])
        pts = float(predict_points(row)[0])
        row["points"] = pts
        fair = float(predict_price(row)[0])

        real = st.session_state.get("dl_real")
        actual = load_wines().set_index("wine_id").loc[real] if real is not None else None
        st.divider()
        kpi_row([("Predicted points", f"{pts:.1f}",
                  f"Average error on held-out reviews: ±{pc['test_metrics']['MAE']:.2f} points"),
                 ("Model's fair price", f"${fair:,.0f}",
                  "Price model given the predicted points, the note and the country"),
                 ("Most likely grape", guesses[0][0], f"{guesses[0][1]:.0%} probability"),
                 ("Words", f"{words}", f"Longer reviews go with higher scores (r = {S['data']['r_words_points']:.2f})")])
        if actual is not None:
            st.caption(f"Real review: **{actual['title']}**. The critic gave **{int(actual['points'])}** points "
                       f"(model off by {pts - actual['points']:+.1f})"
                       + (f", price ${actual['price']:,.0f}" if pd.notna(actual["price"]) else "")
                       + f", grape **{actual['variety']}**. A held-out review: the points model never trained on it.")

        g_col, s_col = st.columns([2, 3], gap="large")
        with g_col:
            st.markdown("**Top 3 grape guesses**")
            gdf = pd.DataFrame(guesses, columns=["variety", "probability"])
            hit = actual["variety"] if actual is not None else None
            fig = go.Figure(go.Bar(x=gdf["probability"], y=gdf["variety"], orientation="h",
                                   marker_color=[theme.GOLD if v == hit else theme.WINE for v in gdf["variety"]],
                                   text=[f"{p:.0%}" for p in gdf["probability"]],
                                   textposition="outside", cliponaxis=False))
            fig.update_layout(height=200, yaxis=dict(autorange="reversed"),
                              xaxis=dict(range=[0, 1], tickformat=".0%"), margin=dict(l=10, r=40, t=10, b=10))
            st.plotly_chart(fig, width="stretch", key="dl_guess")
            st.caption(f"The right grape is in the top 3 for {vc['test_metrics']['top3_accuracy']:.0%} of test reviews"
                       + (" (gold = the real one)." if hit else "."))
        with s_col:
            st.markdown("**Wines whose notes read most like this one**")
            sim = load_recommender().search(note, k=6)
            if real is not None:
                sim = sim[sim["wine_id"] != real]
            sim = sim.head(5)[["wine_id", "title", "country", "variety", "points", "price", "similarity"]]
            ev = st.dataframe(sim.drop(columns="wine_id"), hide_index=True, width="stretch",
                              on_select="rerun", selection_mode="single-row", key="dl_sim",
                              column_config={"price": st.column_config.NumberColumn(format="$%.0f"),
                                             "similarity": st.column_config.ProgressColumn(
                                                 min_value=0, max_value=1, format="%.2f")})
            st.caption("Select a row to open that wine. TF-IDF cosine similarity over 119,928 notes.")
            if ev and ev.selection.rows:
                drill_to(wine_id=int(sim.iloc[ev.selection.rows[0]]["wine_id"]))


# ---------------------------------------------------------------------------
# 2. Model results
# ---------------------------------------------------------------------------
with tab_results:
    pm, cm = pc["test_metrics"], model_card("price")["test_metrics"]
    vm = vc["test_metrics"]
    st.markdown("All numbers are on a held-out 20% test split (seed 42) the models never saw.")
    kpi_row([("Points MAE", f"{pm['MAE']:.2f} pts", f"R² {pm['R²']:.2f}; {pm['within ±2 pts']:.0%} within ±2 points"),
             ("Price median error", f"{cm['median abs % error']:.0%}",
              f"MAE ${cm['MAE ($)']:.2f}; {cm['within 25%']:.0%} within 25%"),
             ("Grape accuracy", f"{vm['accuracy']:.0%}",
              f"Macro F1 {vm['macro_f1']:.2f}; majority-class baseline {vm['majority_class_accuracy']:.0%}"),
             ("Grape top-3", f"{vm['top3_accuracy']:.0%}", "Right grape among the three most likely")])

    st.subheader("Each step up the model ladder")
    c1, c2 = st.columns(2, gap="large")
    for col, kind, metric, prefix, unit in [(c1, "points", "MAE (points)", "", "points"),
                                            (c2, "price", "MAE ($)", "$", "dollars")]:
        b = lab.baselines(kind)
        fig = go.Figure(go.Bar(x=b[metric], y=b["model"], orientation="h",
                               marker_color=[theme.WINE if m.startswith("LightGBM") else theme.MUTED for m in b["model"]],
                               text=[f"{prefix}{v:.2f}" for v in b[metric]], textposition="outside",
                               cliponaxis=False))
        fig.update_layout(height=260, title=f"{kind.title()}: mean absolute error ({unit}), lower is better",
                          yaxis=dict(autorange="reversed"), margin=dict(l=10, r=40, t=40, b=10))
        col.plotly_chart(fig, width="stretch", key=f"dl_ladder_{kind}")
    st.caption("For points, the words alone beat all the metadata; for price, origin and producer beat the words. "
               "Combining both, then swapping Ridge for LightGBM, gives the shipped models.")

    st.subheader("Where the models are wrong")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        pe = lab.table("points_eval")
        box = px.box(pe, x="actual", y="predicted", points=False, color_discrete_sequence=[theme.WINE],
                     labels={"actual": "Critic's score", "predicted": "Predicted score"},
                     title="Points: predictions pull towards the middle")
        box.add_trace(go.Scatter(x=[80, 100], y=[80, 100], mode="lines", hoverinfo="skip",
                                 line=dict(color=theme.GOLD, dash="dash"), name="perfect"))
        box.update_layout(height=360, showlegend=False)
        st.plotly_chart(box, width="stretch", key="dl_pts_box")
        st.caption("Gold line = perfect prediction. Low scores are over-predicted and high ones under-predicted: "
                   "extremes are rare in training, so the model plays safe.")
    with c2:
        pb = lab.table("price_by_band")
        top_band = pb.iloc[-1]
        fig = go.Figure(go.Bar(
            x=pb["band"], y=pb["median_signed_pct"],
            marker_color=[theme.GOLD if b == top_band["band"] else theme.WINE for b in pb["band"]],
            text=[f"{v:+.0%}" for v in pb["median_signed_pct"]], textposition="outside", cliponaxis=False,
            customdata=np.stack([pb["reviews"], pb["median_abs_pct"], pb["mae_dollars"]], axis=-1),
            hovertemplate="%{x}<br>median bias %{y:+.0%}<br>median abs error %{customdata[1]:.0%}"
                          "<br>MAE $%{customdata[2]:.0f}<br>%{customdata[0]:,} test wines<extra></extra>"))
        fig.update_layout(height=360, title="Price: cheap wines over-priced, expensive ones under-priced",
                          yaxis=dict(tickformat="+.0%", title="Median (predicted − actual) / actual"),
                          xaxis_title="Actual price band")
        st.plotly_chart(fig, width="stretch", key="dl_price_band")
        share = top_band["reviews"] / pb["reviews"].sum()
        st.caption(f"Above $150 the model guesses {-top_band['median_signed_pct']:.0%} too low: a note can say "
                   f"'great' but not 'rare' or 'famous'. Only {share:.0%} of test wines sit there.")
    show_data(lab.table("price_by_band").merge(lab.table("points_by_band"), on="band", how="outer",
                                                suffixes=("_price", "_points")).round(3),
              "Error by price band", "datalab_error_by_band.csv")

    st.subheader("Grape classifier: which grapes it can recognise")
    rep = lab.table("variety_report").sort_values("f1")
    c1, c2 = st.columns([2, 3], gap="large")
    with c1:
        fig = go.Figure(go.Bar(
            x=rep["f1"], y=rep["variety"], orientation="h",
            marker_color=[theme.GOLD if v == "Merlot" else theme.WINE for v in rep["variety"]],
            customdata=np.stack([rep["precision"], rep["recall"], rep["support"]], axis=-1),
            hovertemplate="%{y}<br>F1 %{x:.2f}<br>precision %{customdata[0]:.2f}"
                          "<br>recall %{customdata[1]:.2f}<br>%{customdata[2]:,} test reviews<extra></extra>"))
        fig.update_layout(height=520, title="F1 per grape (test set)", xaxis=dict(range=[0, 1]))
        st.plotly_chart(fig, width="stretch", key="dl_f1")
    with c2:
        conf = lab.table("variety_confusion").set_index("actual")
        heat = px.imshow(conf.values, x=list(conf.columns), y=list(conf.index), zmin=0, zmax=1,
                         color_continuous_scale=theme.SEQUENTIAL, aspect="auto",
                         labels=dict(x="Predicted", y="Actual", color="Share of row"),
                         title=f"Confusion matrix: {conf.loc['Merlot', 'Cabernet Sauvignon']:.0%} "
                               "of Merlots are called Cabernet")
        heat.update_traces(hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z:.0%}<extra></extra>")
        heat.update_layout(height=520, xaxis=dict(tickangle=-45), coloraxis_colorbar=dict(tickformat=".0%"))
        st.plotly_chart(heat, width="stretch", key="dl_conf")
    st.caption(f"Grape and style names (cabernet, chard, zin...) are removed before training, so the model must "
               f"read flavour and place. With names left in it scores macro F1 {vc['with_names_linear_svm_macro_f1']:.2f} "
               f"instead of {vm['macro_f1']:.2f}: about a quarter of reviews name the grape outright.")
    show_data(rep.sort_values("f1", ascending=False).round(3), "Per-grape precision, recall, F1",
              "datalab_variety_f1.csv")


# ---------------------------------------------------------------------------
# 3. Grape fingerprints
# ---------------------------------------------------------------------------
with tab_fp:
    st.markdown("The words that push the classifier towards each grape, read straight off its weights. "
                "Place names were kept on purpose, as a sommelier would use them.")
    rep_i = lab.table("variety_report").set_index("variety")
    order = list(rep_i.sort_values("support", ascending=False).index)
    default = "Riesling" if "Riesling" in order else order[0]
    pick = st.pills("Grape", order, default=default, key="dl_fp_pick") or default
    fp = lab.fingerprint(pick)
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        fig = go.Figure(go.Bar(x=fp["weight"], y=fp["word"], orientation="h", marker_color=theme.WINE))
        fig.update_layout(height=420, yaxis=dict(autorange="reversed"),
                          title=f"{pick}: strongest words", xaxis_title="Classifier weight")
        st.plotly_chart(fig, width="stretch", key="dl_fp_bar")
    with c2:
        r = rep_i.loc[pick]
        kpi_row([("F1", f"{r['f1']:.2f}"), ("Recall", f"{r['recall']:.0%}"), ("Test reviews", f"{int(r['support']):,}")])
        if pick == "Merlot":
            st.warning("Merlot's top words are mostly producer names (Northstar, Dwelley, Masseto), not flavours: "
                       "its notes read like Cabernet's or Pinot Noir's.")
        mixed = lab.table("variety_confusion").set_index("actual").loc[pick].drop(pick).sort_values(ascending=False)
        st.markdown("**Most often mistaken for**")
        st.markdown("\n".join(f"- {v}: {s:.0%}" for v, s in mixed.head(3).items()))
        if st.button(f"Browse {pick} wines", key="dl_fp_drill", help="Sets the drill to this grape on every page"):
            drill_to(variety=pick)


# ---------------------------------------------------------------------------
# 4. Data notes
# ---------------------------------------------------------------------------
with tab_notes:
    d, o = S["data"], S.get("overlap_150k", {})
    st.subheader("From raw file to clean table")
    kpi_row([("Raw reviews (130k v2)", f"{d.get('raw_rows_130k', 0):,}"),
             ("Duplicates removed", f"{d.get('duplicates_removed', 0):,}", "Same description and title"),
             ("Dropped (no country or grape)", f"{d.get('dropped_no_country_or_variety', 0):,}"),
             ("Clean reviews", f"{d['clean_rows']:,}")])
    st.markdown(
        f"- **{d['price_missing_share']:.0%}** of wines have no price: kept everywhere except the price model.\n"
        f"- **{d['critic_unknown_share']:.0%}** have no named critic: kept as an 'Unknown' critic.\n"
        f"- **{d['vintage_missing_share']:.1%}** have no vintage in the title (non-vintage wines such as Champagne).")

    if o:
        st.subheader("The older 150k file: a third repeats, half of the rest shared")
        st.markdown(
            f"The dataset also ships an earlier scrape with {o['rows_150k']:,} rows. Matched on the exact review "
            f"text, {o['duplicate_rows_150k']:,} of its rows ({o['duplicate_rows_150k'] / o['rows_150k']:.0%}) "
            f"are repeats, leaving {o['unique_reviews_150k']:,} reviews. {o['shared_reviews']:,} of those are also "
            f"in the 130k file, and there the score agrees {o['same_points_share']:.2%} of the time and the price "
            f"{o['same_price_share']:.2%}.")
        ov = pd.DataFrame({"group": ["Only in the 150k file", "In both", "Only in the 130k file"],
                           "reviews": [o["only_in_150k"], o["shared_reviews"], o["only_in_130k"]],
                           "bar": "Unique reviews"})
        fig = px.bar(ov, x="reviews", y="bar", color="group", orientation="h", text="reviews",
                     color_discrete_sequence=[theme.MUTED, theme.GOLD, theme.WINE])
        fig.update_traces(texttemplate="%{text:,}", textposition="inside")
        fig.update_layout(height=170, barmode="stack", yaxis_title=None, xaxis_title="Unique reviews",
                          legend=dict(orientation="h", y=-0.7, title=None), margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch", key="dl_overlap")
        show_data(ov.drop(columns="bar"), "Overlap counts", "datalab_150k_overlap.csv")
        missing = ", ".join(o.get("columns_missing_in_150k", []))
        extra = o["only_in_150k"] / o["unique_reviews_130k_clean"]
        st.markdown(
            f"**Why it is left out:** it has no {missing} columns, so no critic and no vintage for the score and "
            f"price models. Its {o['only_in_150k']:,} extra reviews ({extra:.0%} more text) are a sensible next "
            "step for the text-only models, the grape guesser and the recommender.")
    else:
        st.info("150k overlap numbers were not computed (the raw file was not present at build time).")

    st.subheader("Source and licence")
    st.markdown(
        "[Wine Reviews](https://www.kaggle.com/datasets/zynicide/wine-reviews) by zackthoutt, scraped from "
        "WineEnthusiast in November 2017, licensed CC BY-NC-SA 4.0. Reviews are Wine Enthusiast's; "
        "this app is a non-commercial portfolio project.")
