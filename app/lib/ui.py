"""Shared UI pieces: page header, myth card, KPI row, breadcrumb, sidebar filters, data expander,
click-to-drill charts and the single-wine card (the deepest drill layer)."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import streamlit as st

from . import theme
from .data import load_wines
from .state import (PRICE_MAX, VINTAGE_RANGE, clear_filters, drill_to, filters_active, get_drill,
                    get_filters, reset_drill)


def inject_css() -> None:
    st.markdown(theme.CSS, unsafe_allow_html=True)


def money(x) -> str:
    """$1,234 or 'n/a'."""
    return "n/a" if x is None or pd.isna(x) else f"${x:,.0f}"


def page_header(title: str, audience: str, intro: str | None = None) -> None:
    """Title + one-line audience tag + optional intro sentence."""
    st.title(title)
    st.caption(f"For {audience}")
    if intro:
        st.write(intro)


def myth_card(myth: str, fact: str, source: str | None = None) -> None:
    """The 'you'd expect X, the data says Y' card every page opens with.
    myth: the common belief (shown struck through). fact: the finding, with its number."""
    src = f"<div class='source'>{html.escape(source)}</div>" if source else ""
    st.markdown(
        f"<div class='myth-card'><div class='myth'>You'd expect: <s>{html.escape(myth)}</s></div>"
        f"<div class='fact'>{html.escape(fact)}</div>{src}</div>",
        unsafe_allow_html=True,
    )


def kpi_row(items: list[tuple]) -> None:
    """items: (label, value) or (label, value, help) tuples, shown as st.metric columns."""
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        c.metric(it[0], it[1], help=it[2] if len(it) > 2 else None)


def show_data(df: pd.DataFrame, label: str = "Show me the data", filename: str = "data.csv") -> None:
    """Expander with the table behind a chart and a CSV download."""
    with st.expander(label):
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button("Download CSV", df.to_csv(index=False).encode(), filename, "text/csv",
                           key=f"dl_{filename}_{label}")


def plot_click(fig, key: str) -> list:
    """Draw a Plotly figure with click/lasso selection; return the customdata of selected points
    (list of lists, [] if none). Not for treemap/sunburst (no selection events). Put the drill value in customdata[0], e.g.
    px.scatter(..., custom_data=['wine_id']) then: sel = plot_click(fig, 'vf_scatter');
    if sel: drill_to(wine_id=sel[0][0])."""
    for tr in fig.data:  # numpy customdata is sent base64-encoded and comes back as a dict
        cd = getattr(tr, "customdata", None)
        if isinstance(cd, np.ndarray):
            tr.customdata = cd.tolist()
    ev = st.plotly_chart(fig, width="stretch", on_select="rerun", key=key,
                         selection_mode=("points", "box", "lasso"))
    pts = (ev or {}).get("selection", {}).get("points", []) if ev else []
    out = []
    for p in pts:
        cd = p.get("customdata")
        if cd is None:
            cd = [p.get("label") or p.get("location") or p.get("x")]
        out.append(cd if isinstance(cd, list) else [cd])
    # Selections persist across reruns; only report a selection once, so a reset drill
    # (e.g. via the breadcrumb) is not re-applied by a stale click.
    seen_key = f"_shell_seen_{key}"
    sig = repr(out)
    if not out:
        st.session_state.pop(seen_key, None)
        return []
    if st.session_state.get(seen_key) == sig:
        return []
    st.session_state[seen_key] = sig
    return out


def render_sidebar_filters() -> None:
    """Global filters; widgets keyed f_* so values persist across pages and live in the URL."""
    df = load_wines()
    sb = st.sidebar
    sb.header("Filters")
    sb.caption("Apply on every page. Clicks on charts set the drill path above each page.")
    sb.multiselect("Country", sorted(df["country"].dropna().unique()), key="f_countries")
    in_scope = df
    narrowed = st.session_state.get("f_countries") or ([get_drill()["country"]] if get_drill()["country"] else [])
    if narrowed:
        in_scope = df[df["country"].isin(narrowed)]
    regions = in_scope["province"].value_counts().index.tolist()
    regions += [r for r in st.session_state.get("f_regions", []) if r not in regions]
    sb.multiselect("Region", regions, key="f_regions", help="Province or state, by number of reviews")
    top_var = df["variety"].value_counts().index.tolist()
    sb.multiselect("Variety", top_var, key="f_varieties", help="Sorted by number of reviews")
    sb.multiselect("Style", ["red", "white", "rose", "sparkling"], key="f_styles")
    critics = sorted(c for c in df["taster_name"].dropna().unique() if c != "Unknown")
    sb.multiselect("Critic", critics, key="f_critics")
    sb.slider("Points", 80, 100, key="f_points")
    sb.slider("Price ($)", 0, PRICE_MAX, key="f_price", step=5, help=f"{PRICE_MAX} means {PRICE_MAX} and up")
    sb.slider("Vintage", VINTAGE_RANGE[0], VINTAGE_RANGE[1], key="f_vintage",
              help=f"{VINTAGE_RANGE[0]} means {VINTAGE_RANGE[0]} or earlier. Wines with no vintage are "
                   "kept until you narrow the range.")
    if sb.button("Clear filters", disabled=not filters_active(), width="stretch"):
        clear_filters()
        st.rerun()


def render_filter_chips() -> None:
    """One line listing active filters (shown under the breadcrumb)."""
    f = get_filters()
    parts = []
    for k, lab in [("countries", "Country"), ("regions", "Region"), ("varieties", "Variety"),
                   ("styles", "Style"), ("critics", "Critic")]:
        if f[k]:
            parts.append(f"{lab}: {', '.join(f[k][:3])}{'…' if len(f[k]) > 3 else ''}")
    if f["points"] != (80, 100):
        parts.append(f"Points {f['points'][0]}-{f['points'][1]}")
    if f["price"] != (None, None):
        lo, hi = f["price"]
        parts.append(f"Price ${lo or 0}-{('$' + str(hi)) if hi else 'any'}")
    if f["vintage"] != (None, None):
        lo, hi = f["vintage"]
        parts.append(f"Vintage {lo or 'any'}-{hi or 'any'}")
    if parts:
        st.caption("Filtered: " + " · ".join(parts))


def render_breadcrumb() -> None:
    """World > country > region > variety > winery > wine, each a button back to that level,
    plus the critic focus as a removable chip."""
    d = get_drill()
    steps = [("World", None)]
    for key, fmt in [("country", "{}"), ("province", "{}"), ("variety", "{}"), ("winery", "🏠 {}")]:
        if d[key]:
            steps.append((fmt.format(d[key]), key))
    if d["wine_id"]:
        steps.append(("🍷 Wine", "wine_id"))
    if len(steps) == 1 and not d["critic"]:
        return
    widths = [1.2 if i == 0 else min(3, 0.6 + len(lab) / 9) for i, (lab, _) in enumerate(steps)]
    extra = [2.4] if d["critic"] else []
    cols = st.columns(widths + extra + [max(0.5, 12 - sum(widths) - sum(extra))], gap="small")
    for i, (lab, key) in enumerate(steps):
        last = i == len(steps) - 1
        if cols[i].button(("› " if i else "🌍 ") + lab, key=f"_shell_crumb_{i}", disabled=last and len(steps) > 1,
                          type="tertiary", help=None if last else "Back to this level"):
            if key is None:
                reset_drill()
            keep = [k for _, k in steps[1:i + 1]]
            drill_to(**{k: None for k in ["country", "province", "variety", "winery", "wine_id"] if k not in keep})
    if d["critic"]:
        if cols[len(steps)].button(f"🖋️ {d['critic']} ✕", key="_shell_crumb_critic",
                                   help="Critic in focus: their reviews only. Click to drop the focus."):
            drill_to(critic=None)


def render_see_in(current: str) -> None:
    """'See this in →' links to every other page, carrying the same filters and selection."""
    from .nav import PAGES, link
    d = get_drill()
    bits = [d[k] for k in ("variety", "winery") if d[k]] or [d["province"] or d["country"]]
    what = " · ".join(b for b in bits if b) or "these filters"
    if d["critic"]:
        what += f" by {d['critic']}"
    others = [p for p in PAGES if p.title != current]
    cols = st.columns([1.6] + [1] * len(others))
    cols[0].markdown(f"<div class='see-in'>See <b>{html.escape(what)}</b> in →</div>", unsafe_allow_html=True)
    for c, p in zip(cols[1:], others):
        link(p.title, container=c)


def shell_header(current: str) -> None:
    """Breadcrumb, filter chips and cross-page links, drawn by Home.py above every page."""
    render_breadcrumb()
    render_filter_chips()
    d = get_drill()
    if any(d[k] for k in ("country", "province", "variety", "winery", "critic")) or filters_active():
        render_see_in(current)


# --------------------------------------------------------------------------- the wine card
def _fair_price(w: pd.Series) -> tuple[float, bool]:
    """(fair price, held out of training?) from the precomputed file, else scored live."""
    from .data import load_fair
    fair = load_fair()
    hit = fair.loc[fair["wine_id"] == int(w["wine_id"])]
    if len(hit):
        return float(hit["fair_price"].iloc[0]), bool(hit["held_out"].iloc[0])
    from .models import predict_price
    return float(predict_price(pd.DataFrame([w]))[0]), True


def wine_card(wine_id: int) -> None:
    """The deepest layer, shared by every page: the critic's score next to the points model's,
    the price next to the price model's fair price (the bargain gap), the variety model's guess,
    the critic's lean, five wines whose notes read alike, and jumps to every page."""
    from .data import critic_lean, get_wine
    from .models import predict_points, predict_variety, similar_wines
    from .nav import go_to
    try:
        w = get_wine(wine_id)
    except KeyError:
        st.warning(f"No wine with id {wine_id}.")
        if st.button("← Back"):
            drill_to(wine_id=None)
        return
    st.subheader(w["title"])
    st.caption(" · ".join(str(x) for x in [w["variety"], w["winery"], w["province"], w["country"]]
                          if isinstance(x, str)))
    price, fair, held_out, pred_pts = w["price"], np.nan, False, np.nan
    try:
        pred_pts = float(predict_points(pd.DataFrame([w]))[0])
        if pd.notna(price):
            fair, held_out = _fair_price(w)
    except Exception as e:  # models are optional for the card
        st.info(f"Model predictions unavailable: {e}")
    gap = fair - price if pd.notna(price) and pd.notna(fair) else np.nan
    kpi_row([
        ("Critic's score", int(w["points"])),
        ("Model's score", f"{pred_pts:.1f}" if pd.notna(pred_pts) else "n/a",
         "What the points model expects from the note, price and origin"),
        ("Price", money(price)),
        ("Model's fair price", money(fair),
         "What the price model expects for this score, region, grape, critic and note"
         + ("" if held_out else ". This wine was in the model's training data, so the fair price leans toward the real one.")),
        ("Bargain gap", "n/a" if pd.isna(gap) else f"{'+' if gap >= 0 else '-'}${abs(gap):,.0f}",
         "Fair price minus price: positive means the model thinks it is worth more than it costs"),
    ])
    if pd.notna(gap):
        ratio = fair / price
        if ratio >= 1.4:
            st.success(f"Bargain: the model would price this at {ratio:.1f}x what it costs.")
        elif ratio <= 0.7:
            st.warning(f"Pricey: the model would price this at {ratio:.1f}x what it costs.")

    note, side = st.columns([3, 2])
    with note:
        st.markdown(f"> {w['description']}")
        st.caption(f"Reviewed by {w['taster_name']}"
                   + (f" · vintage {int(w['vintage'])}" if pd.notna(w.get("vintage")) else "")
                   + f" · {int(w['desc_len'])} words")
    with side:
        try:
            guesses = predict_variety(w["description"], top=3)
            top, p = guesses[0]
            verdict = "✅ right" if top == w["variety"] else f"❌ it is {w['variety']}"
            st.markdown(f"**Grape guess from the note:** {top} ({p:.0%}), {verdict}")
            st.caption("Next guesses: " + ", ".join(f"{v} {q:.0%}" for v, q in guesses[1:])
                       + ". Grape names are masked, so the model reads only the flavours.")
        except Exception as e:
            st.caption(f"Variety model unavailable: {e}")
        critic = w["taster_name"]
        if isinstance(critic, str) and critic != "Unknown":
            lean = float(critic_lean().get(critic, 0.0))
            st.markdown(f"**Critic's lean:** {critic} scores {abs(lean):.2f} pts "
                        f"{'above' if lean >= 0 else 'below'} peers on the same country and grape.")
            st.caption(f"Critic-adjusted score: {w['points'] - lean:.1f}.")
        else:
            st.caption("No named critic, so no lean to adjust for.")

    st.markdown("**Five wines whose notes read alike** (select one to open it)")
    try:
        sim = similar_wines(wine_id, k=5)[["wine_id", "title", "country", "variety", "points", "price", "similarity"]]
        ev = st.dataframe(sim.drop(columns="wine_id"), hide_index=True, width="stretch",
                          on_select="rerun", selection_mode="single-row", key=f"sim_{wine_id}",
                          column_config={"price": st.column_config.NumberColumn(format="$%.0f"),
                                         "similarity": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
        rows = ev.selection.rows if ev else []
        if rows and st.session_state.get(f"_shell_seen_sim_{wine_id}") != rows:
            st.session_state[f"_shell_seen_sim_{wine_id}"] = rows
            drill_to(wine_id=int(sim.iloc[rows[0]]["wine_id"]))
    except Exception as e:
        st.info(f"Recommender unavailable: {e}")

    st.markdown("**Explore around this wine**")
    c = st.columns(3) + st.columns(3)
    region = w["province"] if isinstance(w["province"], str) else None
    if c[0].button("← Back", width="stretch", key="_shell_card_back"):
        drill_to(wine_id=None)
    if c[1].button(f"🗺️ {region or w['country']} on Market Map", width="stretch", key="_shell_card_mm"):
        go_to("Market Map", country=w["country"], province=region, wine_id=None)
    if c[2].button(f"🏠 {w['winery']}", width="stretch", key="_shell_card_winery",
                   help="Winery profile on Market Map"):
        go_to("Market Map", country=w["country"], province=region, winery=w["winery"], wine_id=None)
    if c[3].button(f"💰 {w['variety']} bargains", width="stretch", key="_shell_card_vf",
                   help="Value Finder for this grape in this region"):
        go_to("Value Finder", country=w["country"], province=region, variety=w["variety"], wine_id=None)
    if isinstance(critic, str) and critic != "Unknown":
        if c[4].button(f"🖋️ {critic}", width="stretch", key="_shell_card_cd", help="Critics' Desk for this critic"):
            go_to("Critics' Desk", critic=critic, wine_id=None)
    if c[5].button("🧪 Score this note", width="stretch", key="_shell_card_dl",
                   help="Open the note in the Data Lab's live models"):
        st.session_state["dl_note"] = w["description"]
        st.session_state["dl_real"] = int(w["wine_id"])
        st.session_state["dl_country"] = w["country"] if isinstance(w["country"], str) else "Unknown"
        st.session_state["dl_has_price"] = bool(pd.notna(price))
        if pd.notna(price):
            st.session_state["dl_price"] = float(price)
        go_to("Data Lab", wine_id=None)
