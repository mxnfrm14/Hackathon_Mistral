"""Plotly figures for the demo screen."""

from __future__ import annotations

from datetime import date, timedelta

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .contract import DemoRun

FONT = dict(family="Inter, Segoe UI, Arial, sans-serif", size=14, color="#1F2328")
INK = "#1F2328"
MUTED = "#6E7781"
GRID = "#E6E8EB"
BAND = {"purchase_price_eur": "rgba(15, 155, 168, 0.22)", "demand_kg": "rgba(250, 80, 15, 0.18)"}
LINE = {"purchase_price_eur": "#0B6F78", "demand_kg": "#B23A06"}
EVENT_FILL = "rgba(255, 196, 0, 0.18)"
RED = "#D1242F"

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def fr_date(d: date | str) -> str:
    d = date.fromisoformat(d) if isinstance(d, str) else d
    return f"{MONTHS[d.month - 1]} {d.day}"


def week_label(run: DemoRun, week: int) -> str:
    points = run.forecast("demand_kg") or run.forecast("purchase_price_eur")
    if week < len(points):
        return f"W{week} · {fr_date(points[week].target_week)}"
    return f"W{week}"


def fan_chart(run: DemoRun) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.08,
        subplot_titles=("Purchase price (€/kg)", "Demand (kg/week)"),
    )
    for col, variable in ((1, "purchase_price_eur"), (2, "demand_kg")):
        pts = run.forecast(variable)
        if not pts:
            continue
        x = [date.fromisoformat(p.target_week) for p in pts]
        unit = "€/kg" if variable == "purchase_price_eur" else "kg"
        fmt = ".2f" if variable == "purchase_price_eur" else ".0f"
        fig.add_trace(
            go.Scatter(
                x=x,
                y=[p.p90 for p in pts],
                mode="lines",
                line=dict(width=0),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=[p.p10 for p in pts],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor=BAND[variable],
                name="P10 – P90",
                showlegend=False,
                customdata=[[p.p90, p.p50] for p in pts],
                hovertemplate=f"P10 %{{y:{fmt}}} · P50 %{{customdata[1]:{fmt}}} · "
                f"P90 %{{customdata[0]:{fmt}}} {unit}<extra></extra>",
            ),
            row=1,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=[p.p50 for p in pts],
                mode="lines+markers",
                name="P50",
                line=dict(color=LINE[variable], width=3),
                marker=dict(size=8),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=col,
        )
        peak = max(pts, key=lambda p: p.p50)
        if peak.p50 > 1.15 * min(p.p50 for p in pts):
            fig.add_annotation(
                x=date.fromisoformat(peak.target_week),
                y=peak.p90,
                text=f"peak {peak.p50:{fmt}}",
                showarrow=True,
                arrowhead=0,
                ay=-36,
                font=dict(size=15, color=INK),
                row=1,
                col=col,
            )
        for ev in run.events:
            start, end = date.fromisoformat(ev.start), date.fromisoformat(ev.end)
            if end < x[0] or start > x[-1] + timedelta(days=6):
                continue
            fig.add_vrect(
                x0=start, x1=end, fillcolor=EVENT_FILL, line_width=0, layer="below", row=1, col=col
            )
            fig.add_annotation(
                x=start + (end - start) / 2,
                y=0.02,
                yref="y domain",
                text=ev.label.split()[0],
                showarrow=False,
                yanchor="bottom",
                font=dict(size=14, color=MUTED),
                row=1,
                col=col,
            )
    fig.update_xaxes(tickformat="%b %d", tickfont=dict(size=14), gridcolor=GRID, showline=False)
    fig.update_yaxes(tickfont=dict(size=14), gridcolor=GRID, zeroline=False, rangemode="tozero")
    fig.update_annotations(font_size=17, selector=dict(text="Purchase price (€/kg)"))
    fig.update_annotations(font_size=17, selector=dict(text="Demand (kg/week)"))
    fig.update_layout(
        height=330,
        margin=dict(l=10, r=10, t=48, b=10),
        font=FONT,
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="x unified",
    )
    return fig


def stock_chart(run: DemoRun, peak_kg: list[float], weeks: list[int], capacity: float) -> go.Figure:
    y = [peak_kg[w] if w < len(peak_kg) else 0 for w in weeks]
    colors = [RED if v > capacity + 1e-6 else "#8C959F" for v in y]
    fig = go.Figure(
        go.Bar(
            x=[f"W{w}" for w in weeks],
            y=y,
            marker=dict(color=colors, cornerradius=4),
            hovertemplate="%{x} : %{y:.0f} kg<extra></extra>",
            text=[f"{v:.0f}" for v in y],
            textposition="outside",
            textfont=dict(size=14),
        )
    )
    fig.add_hline(
        y=capacity,
        line=dict(color=RED, width=2, dash="dash"),
        annotation_text=f"capacity {capacity:.0f} kg",
        annotation_position="top left",
        annotation_font=dict(size=14, color=RED),
    )
    fig.update_layout(
        title=dict(text="Projected stock after delivery (kg)", font=dict(size=17)),
        height=280,
        margin=dict(l=10, r=10, t=50, b=10),
        font=FONT,
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False,
        yaxis=dict(range=[0, max(y + [capacity]) * 1.22], gridcolor=GRID, tickfont=dict(size=14)),
        xaxis=dict(tickfont=dict(size=14)),
    )
    return fig
