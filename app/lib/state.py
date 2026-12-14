"""One shared selection for the whole app, kept in st.session_state and mirrored to the URL.

Two parts, both global (every page reads them, every click writes them):

Filters (sidebar):  get_filters() -> dict(countries, regions, varieties, critics, styles,
                    points=(lo, hi), price=(lo|None, hi|None), vintage=(lo|None, hi|None))
Drill path:         World > country > region (province) / variety > winery > wine
                    get_drill() -> dict(country, province, variety, winery, wine_id, critic)
                    `critic` is a focus, not a level: it sits beside the path and survives
                    geographic drills (set it from any critic click).
                    drill_level() -> 'world' | 'country' | 'region' | 'winery' | 'wine'
                    drill_to(**kw) sets keys and reruns; drill_up() / reset_drill()

The URL is the source of truth when it changes from outside the app (browser back/forward,
a pasted link): init_state() re-reads it whenever it differs from what the app last wrote.
"""
from __future__ import annotations

import streamlit as st

DRILL_KEYS = ["country", "province", "variety", "winery", "wine_id"]   # path, top to bottom
SELECTION_KEYS = DRILL_KEYS + ["critic"]                                 # path + critic focus
SIBLINGS = {"province": "variety", "variety": "province"}                # set together, no clearing
PRICE_MAX = 500           # slider top; 500 means "500 and up"
VINTAGE_RANGE = (1990, 2017)  # slider ends; 1990 means "1990 or earlier"
POINTS_RANGE = (80, 100)

_QP = {"country": "country", "province": "region", "variety": "variety", "winery": "winery",
       "wine_id": "wine", "critic": "critic"}
_LIST_FILTERS = [("f_countries", "c"), ("f_regions", "r"), ("f_varieties", "v"),
                 ("f_critics", "t"), ("f_styles", "s")]
_RANGE_FILTERS = [("f_points", "pts", POINTS_RANGE), ("f_price", "price", (0, PRICE_MAX)),
                  ("f_vintage", "vin", VINTAGE_RANGE)]
_LIST_QP = {q for _, q in _LIST_FILTERS}


def _url_now() -> dict:
    qp = st.query_params
    return {k: (sorted(qp.get_all(k)) if k in _LIST_QP else qp.get(k)) for k in qp}


def _seed_from_url() -> None:
    ss, qp = st.session_state, st.query_params
    drill = {k: qp.get(q) or None for k, q in _QP.items()}
    try:
        drill["wine_id"] = int(drill["wine_id"]) if drill["wine_id"] else None
    except ValueError:
        drill["wine_id"] = None
    ss["drill"] = drill
    for key, q in _LIST_FILTERS:
        ss[key] = [x for x in qp.get_all(q) if x]
    for key, q, default in _RANGE_FILTERS:
        try:
            lo, hi = (int(x) for x in qp.get(q, "").split("-"))
            ss[key] = (lo, hi)
        except ValueError:
            ss[key] = default


def init_state(page: str = "") -> None:
    """Call once per run, after st.navigation and before any widget, with the page's url_path.
    Seeds state from the URL on a session's first run, and again whenever the URL changed outside
    the app (browser back/forward, an edited or pasted link). Moving to another page drops the
    query string in Streamlit, so an empty URL on a new page keeps the state (and sync rewrites it)."""
    ss = st.session_state
    url = _url_now()
    changed = url != ss.get("_shell_url") and (bool(url) or page == ss.get("_shell_page"))
    if not ss.get("_shell_ready") or changed:
        _seed_from_url()
        ss["_shell_ready"] = True
        ss["_shell_url"] = url
    ss["_shell_page"] = page
    carry = ss.pop("_shell_carry", None)     # filters handed over by a page jump (see carry_filters)
    if carry:
        for key, v in carry.items():
            ss[key] = v
    for key, _, default in _RANGE_FILTERS:   # a range slider's state must stay a (lo, hi) pair
        v = ss.get(key)
        if not (isinstance(v, (tuple, list)) and len(v) == 2):
            ss[key] = tuple(default)


def _range(key: str, default: tuple) -> tuple:
    v = st.session_state.get(key, default)
    return tuple(v) if isinstance(v, (tuple, list)) and len(v) == 2 else tuple(default)


def get_filters() -> dict:
    ss = st.session_state
    plo, phi = _range("f_price", (0, PRICE_MAX))
    vlo, vhi = _range("f_vintage", VINTAGE_RANGE)
    return {
        "countries": list(ss.get("f_countries", [])),
        "regions": list(ss.get("f_regions", [])),
        "varieties": list(ss.get("f_varieties", [])),
        "critics": list(ss.get("f_critics", [])),
        "styles": list(ss.get("f_styles", [])),
        "points": _range("f_points", POINTS_RANGE),
        "price": (plo or None, None if phi >= PRICE_MAX else phi),
        "vintage": (None if vlo <= VINTAGE_RANGE[0] else vlo, None if vhi >= VINTAGE_RANGE[1] else vhi),
    }


def filters_active() -> bool:
    f = get_filters()
    return any(f[k] for k in ("countries", "regions", "varieties", "critics", "styles")) or \
        f["points"] != POINTS_RANGE or f["price"] != (None, None) or f["vintage"] != (None, None)


def clear_filters() -> None:
    ss = st.session_state
    for key, _ in _LIST_FILTERS:
        ss[key] = []
    for key, _, default in _RANGE_FILTERS:
        ss[key] = default


def carry_filters() -> None:
    """Call before st.switch_page: widget state can be dropped on an in-script page switch, so
    park the filter values for init_state() to restore on the next page."""
    ss = st.session_state
    ss["_shell_carry"] = {key: (list(ss.get(key, [])) if key in dict(_LIST_FILTERS) else _range(key, d))
                          for key, d in [(k, []) for k, _ in _LIST_FILTERS] + [(k, d) for k, _, d in _RANGE_FILTERS]}


def get_drill() -> dict:
    d = st.session_state.setdefault("drill", {k: None for k in SELECTION_KEYS})
    return {k: d.get(k) for k in SELECTION_KEYS}


def drill_level() -> str:
    d = get_drill()
    if d["wine_id"]:
        return "wine"
    if d["winery"]:
        return "winery"
    if d["province"] or d["variety"]:
        return "region"
    if d["country"]:
        return "country"
    return "world"


def drill_to(rerun: bool = True, **kw) -> None:
    """Set selection keys, e.g. drill_to(country='France'), drill_to(winery='Ridge'),
    drill_to(critic='Roger Voss'), drill_to(wine_id=1234). Setting a path level clears the levels
    below it unless they are given too (province and variety are siblings and keep each other).
    Pass None to clear a key."""
    d = get_drill()
    for k in kw:
        if k not in SELECTION_KEYS:
            raise KeyError(k)
    for k, v in kw.items():
        d[k] = int(v) if (k == "wine_id" and v is not None) else v
        if v is not None and k in DRILL_KEYS:
            for lower in DRILL_KEYS[DRILL_KEYS.index(k) + 1:]:
                if lower not in kw and SIBLINGS.get(k) != lower:
                    d[lower] = None
    st.session_state["drill"] = d
    if rerun:
        st.rerun()


def drill_up() -> None:
    d = get_drill()
    for k in reversed(DRILL_KEYS):
        if d[k]:
            d[k] = None
            break
    st.session_state["drill"] = d
    st.rerun()


def reset_drill(keep_critic: bool = True) -> None:
    crit = get_drill()["critic"] if keep_critic else None
    st.session_state["drill"] = {**{k: None for k in SELECTION_KEYS}, "critic": crit}
    st.rerun()


def selection_url() -> dict:
    """The query-param dict for the current filters and selection (what sync writes)."""
    ss, d = st.session_state, get_drill()
    want = {q: str(d[k]) for k, q in _QP.items() if d.get(k)}
    for key, q in _LIST_FILTERS:
        if ss.get(key):
            want[q] = sorted(ss[key])
    for key, q, default in _RANGE_FILTERS:
        v = _range(key, default)
        if v != tuple(default):
            want[q] = f"{v[0]}-{v[1]}"
    return want


def sync_query_params() -> None:
    """Mirror filters + selection into the URL (each change is a browser history entry, so
    back/forward walk the drill). Called by Home.py at the end of every run."""
    want = selection_url()
    if _url_now() != want:
        st.query_params.from_dict(want)
    st.session_state["_shell_url"] = _url_now()
