"""Reusable UI pieces and Plotly charts (dark theme)."""
import html
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st

from config import settings as cfg


def hero() -> None:
    st.markdown(
        f"<div class='hero'><h1>{html.escape(cfg.APP_TITLE)}</h1><p>{html.escape(cfg.APP_SUBTITLE)}</p></div>",
        unsafe_allow_html=True)


def card(label: str, value, sub: str = "") -> str:
    s = f"<div class='sub'>{html.escape(str(sub))}</div>" if sub else ""
    return (f"<div class='card'><div class='lbl'>{html.escape(str(label))}</div>"
            f"<div class='val'>{html.escape(str(value))}</div>{s}</div>")


def cards_row(items: List[tuple]) -> None:
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        col.markdown(card(*it), unsafe_allow_html=True)


def tag(text: str) -> None:
    st.markdown(f"<span class='tag'>{html.escape(text)}</span>", unsafe_allow_html=True)


def legend() -> None:
    st.markdown(
        "<div class='legend'>"
        f"<div><span class='sw' style='background:{cfg.RECT_HEX['RED']}'></span>RED RECTANGLE = BLUE CAR</div>"
        f"<div><span class='sw' style='background:{cfg.RECT_HEX['BLUE']}'></span>BLUE RECTANGLE = OTHER COLOUR CAR</div>"
        f"<div><span class='sw' style='background:{cfg.RECT_HEX['GREEN']}'></span>GREEN RECTANGLE = PERSON</div>"
        "</div>", unsafe_allow_html=True)


# ---------------- charts ----------------
def _dark(fig, height: int = 330):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#E6EEF8",
                      height=height, margin=dict(l=10, r=10, t=40, b=10), legend=dict(bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(gridcolor="#1F3358")
    fig.update_yaxes(gridcolor="#1F3358")
    return fig


def colour_pie(counts: Dict[str, int]):
    import plotly.graph_objects as go
    fig = go.Figure(go.Pie(labels=list(counts), values=list(counts.values()), hole=0.45,
                           marker=dict(colors=[cfg.COLOUR_HEX[c] for c in counts], line=dict(color="#0B1426", width=2)),
                           textinfo="label+percent"))
    fig.update_layout(title="Car colour distribution", showlegend=False)
    return _dark(fig)


def blue_vs_other_bar(blue: int, other: int, title: str = "Blue cars vs other-colour cars"):
    import plotly.graph_objects as go
    fig = go.Figure(go.Bar(x=["Blue cars", "Other-colour cars"], y=[blue, other],
                           marker_color=["#2563EB", "#94A3B8"], text=[blue, other], textposition="outside"))
    fig.update_layout(title=title, yaxis_title="Cars")
    return _dark(fig)


def category_bar(categories: Dict[str, int]):
    import plotly.graph_objects as go
    fig = go.Figure(go.Bar(x=[k.capitalize() for k in categories], y=list(categories.values()),
                           marker_color="#22D3EE", text=list(categories.values()), textposition="outside"))
    fig.update_layout(title="Vehicle category distribution", yaxis_title="Detections")
    return _dark(fig)


def pedestrian_indicator(n: int, title: str = "Pedestrians detected"):
    import plotly.graph_objects as go
    fig = go.Figure(go.Indicator(mode="number", value=n, title={"text": title},
                                 number={"font": {"color": "#22C55E", "size": 64}}))
    return _dark(fig, 220)


def confidence_bar(df: pd.DataFrame):
    import plotly.graph_objects as go
    fig = go.Figure(go.Bar(x=df["Detection ID"], y=df["Detection Confidence (%)"], marker_color="#38BDF8"))
    fig.update_layout(title="Detection confidence per object (model confidence)", yaxis_title="%", yaxis_range=[0, 100])
    return _dark(fig)


def timeline_chart(df: pd.DataFrame, x: str, cols: List[str], title: str):
    import plotly.graph_objects as go
    palette = {"Cars": "#22D3EE", "Blue Cars": "#2563EB", "Other-colour Cars": "#94A3B8", "Pedestrians": "#22C55E"}
    fig = go.Figure()
    for c in cols:
        fig.add_trace(go.Scatter(x=df[x], y=df[c], mode="lines", name=c, line=dict(color=palette.get(c))))
    fig.update_layout(title=title, xaxis_title=x, yaxis_title="Count in frame")
    return _dark(fig, 300)
