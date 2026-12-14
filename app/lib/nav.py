"""The app's pages in one place: Home.py builds the navigation from PAGES, and the shared
"See this in" links, the wine card and the Overview myth carousel jump between them with go_to()."""
from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from .state import carry_filters, drill_to, selection_url


@dataclass(frozen=True)
class PageInfo:
    file: str          # relative to app/
    title: str
    icon: str
    url: str
    lens: str          # what this page shows for the current selection ("See this in" tooltip)


PAGES = [
    PageInfo("pages/1_Overview.py", "Overview", "🌍", "overview", "headline numbers and top wines"),
    PageInfo("pages/2_Value_Finder.py", "Value Finder", "💰", "value", "bargains and the model's fair prices"),
    PageInfo("pages/3_Market_Map.py", "Market Map", "🗺️", "market", "volume, quality, vintages and wineries"),
    PageInfo("pages/4_Critics_Desk.py", "Critics' Desk", "🖋️", "critics", "who scored it and how they lean"),
    PageInfo("pages/5_Data_Lab.py", "Data Lab", "🧪", "lab", "what the models read and how well"),
]
BY_TITLE = {p.title: p for p in PAGES}


def go_to(title: str, **selection) -> None:
    """Set selection keys (as drill_to) and switch page, carrying filters + selection in the URL."""
    if selection:
        drill_to(rerun=False, **selection)
    want = selection_url()
    st.session_state["_shell_url"] = want
    carry_filters()
    st.switch_page(BY_TITLE[title].file, query_params=want)


def link(title: str, label: str | None = None, container=st, **kw) -> None:
    """A page link that keeps the current filters and selection."""
    p = BY_TITLE[title]
    container.page_link(p.file, label=label or p.title, icon=p.icon, query_params=selection_url(),
                        help=f"{p.title}: {p.lens}", **kw)
