# App contract (app/lib)

Run from repo root: `streamlit run app/Home.py`. `Home.py` owns `st.set_page_config`, `st.navigation`
(built from `lib.nav.PAGES`), the sidebar filters, the breadcrumb, filter chips, the "See this in →"
links, URL sync and the single-wine card. Pages must NOT call `set_page_config` or draw their own
sidebar filters or breadcrumb. Page files: `app/pages/<n>_<Name>.py`; page-private helpers:
`app/lib/pages/<name>_*.py`. Import as `from lib.x import ...`. Shell widget/session keys start with
`f_`, `_shell_` or `drill`; avoid those prefixes. The Overview is the default page, so its URL is `/`.

## One selection for the whole app (lib.state)
- Filters (sidebar widgets `f_*`): `get_filters() -> dict(countries, regions, varieties, critics, styles,
  points=(lo, hi), price=(lo|None, hi|None), vintage=(lo|None, hi|None))`. `filters_active()`, `clear_filters()`.
- Selection: `get_drill() -> dict(country, province, variety, winery, wine_id, critic)`.
  Path: World > country > province (region) / variety > winery > wine. `critic` is a focus beside the
  path: it survives geographic drills and narrows other pages to that critic's reviews.
- `drill_to(**kw)` sets keys and reruns, e.g. `drill_to(country="France")`, `drill_to(winery="Ridge")`,
  `drill_to(critic="Roger Voss")`, `drill_to(wine_id=123)`. A path level clears the levels below it unless
  given too (province and variety keep each other). Pass `None` to clear a key. `drill_up()`, `reset_drill()`.
- `drill_level() -> 'world'|'country'|'region'|'winery'|'wine'`.
- URL: everything is mirrored to query params (`country region variety winery wine critic`, lists
  `c r v s t`, ranges `pts price vin`), one browser history entry per change. `init_state(page)` re-reads
  the URL when it changes from outside (Back/Forward, pasted link); moving between pages keeps the state.
- When `wine_id` is set, Home.py shows the wine card INSTEAD of the page.

## lib.nav
- `PAGES` (file, title, icon, url, lens), `BY_TITLE`.
- `go_to(title, **selection)`: set selection keys and switch page, keeping filters. Use it for any
  cross-page button. `link(title, label=None, container=st)`: a page link that keeps the selection.

## lib.data
- `load_wines()` cached, all 119,928 rows, plus `style` and `price_band`. Critic names are cleaned (no `\xa0`).
- `filtered_wines(ignore=())`: sidebar filters + the selection. `ignore` drops selection keys a page
  compares side by side, e.g. Critics' Desk uses `ignore=("critic",)`, Market Map `ignore=("winery",)`.
- `apply_filters(df, filters)`, `apply_drill(df, drill, ignore=())`, `get_wine(wine_id)`, `summarise(df, by)`.
- `load_fair()` cached: wine_id, fair_price, held_out from `models/fair_price.parquet` (scored live if missing).
- `critic_lean()` cached: points each critic sits above/below peers on the same country and grape.
- `load_raw_150k()` (None when the CSV is absent, e.g. on Spaces).

## lib.ui
- `page_header(title, audience, intro=None)`, `myth_card(myth, fact, source=None)` (every page opens with one),
  `kpi_row([(label, value[, help]), ...])`, `show_data(df, label, filename)`, `money(x)`.
- `plot_click(fig, key) -> list[list]`: draws a Plotly chart with click/box/lasso select and returns each
  selected point's customdata (put the drill value in `custom_data[0]`). Each selection is reported once.
  Bar, scatter, bubble and choropleth clicks work; Plotly treemap/sunburst clicks never reach Streamlit.
- `wine_card(wine_id)`: the shared deepest layer (already wired in Home.py).

## lib.charts
- `click_treemap(df, label, size="reviews", color="avg_points", ...)`: a treemap whose boxes are clickable
  (squarified layout drawn as bars). Use it with `plot_click` instead of `go.Treemap`.

## lib.models
- `predict_points(df)`, `predict_price(df)` (USD), `predict_variety(text, top=3)`, `similar_wines(wine_id, k=5)`,
  `load_recommender()`, `model_card('points'|'price'|'variety')`.

## lib.theme
`WINE, GOLD, INK, MUTED, GRID, CATEGORICAL, STYLE_COLORS, SEQUENTIAL, DIVERGING`. The Plotly default
template is `plotly_white+wine`; use `GOLD` for the surprising point and `WINE` for the main series.
Use `width="stretch"` (not `use_container_width`).

## Shipping
Precomputed files must ship with the app: `app/data/datalab/` (`python app/lib/pages/datalab_build.py`)
and `models/fair_price.parquet` (`python -m app.lib.pages.value_finder_data`), plus the model binaries.

## Tests
`pytest tests/test_app.py` (AppTest, all pages at every drill level) and `python tests/browser_check.py`
against a running app (real Chrome via Playwright: clicks, jumps, Back/Forward).
Known AppTest quirk: after a button click it re-sends range sliders as single numbers; `init_state`
guards against it, and the browser check covers ranges.
