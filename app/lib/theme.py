"""One colour system for every page. Use these constants and the 'wine' Plotly template."""
import plotly.graph_objects as go
import plotly.io as pio

WINE = "#7B1E3A"        # primary accent (brand)
GOLD = "#C9A227"        # highlight: the "surprise" in a chart
INK = "#2B2B2B"
MUTED = "#8A8A8A"
GRID = "#E6E1DC"
BG = "#FBF8F5"

# Categorical order for series (accent first). Style colours are fixed by meaning.
CATEGORICAL = ["#7B1E3A", "#3E7CB1", "#C9A227", "#5B8C5A", "#9C6ADE", "#E07A5F", "#4A4E69", "#2A9D8F"]
STYLE_COLORS = {"red": "#7B1E3A", "white": "#D9B44A", "rose": "#E8A0A8", "sparkling": "#8FB8DE", "unknown": "#B0B0B0"}
SEQUENTIAL = ["#F6EDEF", "#E3BFC9", "#C98A9C", "#A8536E", "#7B1E3A", "#4E0F24"]  # low -> high points
DIVERGING = ["#3E7CB1", "#A9C6E0", "#F2F0EE", "#E3BFC9", "#7B1E3A"]          # below -> above average

pio.templates["wine"] = go.layout.Template(
    layout=dict(
        font=dict(family="Inter, system-ui, sans-serif", color=INK, size=13),
        colorway=CATEGORICAL,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor=GRID, zeroline=False, linecolor=GRID),
        yaxis=dict(gridcolor=GRID, zeroline=False, linecolor=GRID),
        margin=dict(l=10, r=10, t=40, b=10),
        hoverlabel=dict(bgcolor="white", font_size=12),
        colorscale=dict(sequential=[[i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)],
                        diverging=[[i / (len(DIVERGING) - 1), c] for i, c in enumerate(DIVERGING)]),
    )
)
pio.templates.default = "plotly_white+wine"

CSS = f"""
<style>
.myth-card {{border-left: 6px solid {WINE}; background: white; padding: 14px 18px; border-radius: 8px;
  margin: 4px 0 18px 0; box-shadow: 0 1px 2px rgba(0,0,0,.06);}}
.myth-card .myth {{color: {MUTED}; font-size: 0.95rem;}}
.myth-card .myth s {{text-decoration-color: {WINE};}}
.myth-card .fact {{color: {INK}; font-size: 1.25rem; font-weight: 600; margin-top: 4px;}}
.myth-card .source {{color: {MUTED}; font-size: 0.8rem; margin-top: 6px;}}
.crumb {{color: {MUTED}; font-size: 0.9rem; margin-bottom: 6px;}}
.crumb b {{color: {WINE};}}
.see-in {{color: {MUTED}; font-size: 0.9rem; padding-top: 6px;}}
.see-in b {{color: {WINE};}}
</style>
"""
