"""Plotly figures for the dashboard.

One rule everywhere (CLAUDE.md): a SOLID line is measured data, a DASHED line is a forecast.
"""

from __future__ import annotations

from datetime import date, timedelta

import plotly.graph_objects as go

from .contract import CalendarEvent, Series

FONT = dict(family="Inter, Segoe UI, Arial, sans-serif", size=14, color="#2B2118")
INK = "#2B2118"
MUTED = "#8A7B6D"
GRID = "#F1EAE0"
AXIS = "#E8DFD2"
BAND = {
    "sales": "rgba(250, 80, 15, 0.16)",
    "usage": "rgba(151, 52, 181, 0.14)",
    "price": "rgba(15, 155, 168, 0.20)",
    "bake_hours": "rgba(120, 120, 120, 0.18)",
}
LINE = {"sales": "#B23A06", "usage": "#7B2A94", "price": "#0B6F78", "bake_hours": "#4A4A4A"}
EVENT_FILL = "rgba(214, 158, 46, 0.16)"
RED = "#B42318"
NEUTRAL_BAR = "#C9B8A3"

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
EVENT_LABELS = {
    "galette_season": "Galette season",
    "christmas": "Christmas",
    "easter": "Easter",
    "chandeleur": "Chandeleur",
    "new_year_eve": "New Year's Eve",
    "mothers_day": "Mother's Day",
}


def fr_date(d: date | str) -> str:
    d = date.fromisoformat(d[:10]) if isinstance(d, str) else d
    return f"{MONTHS[d.month - 1]} {d.day}"


def event_label(name: str) -> str:
    return EVENT_LABELS.get(name, name.replace("_", " ").capitalize())


def week_label(series: Series | None, week: int) -> str:
    """Forecast week number (1..8) as 'W1 · Dec 7'."""
    if series:
        for p in series.forecast:
            if p.week == week:
                return f"W{week} · {fr_date(p.target_week)}"
    return f"W{week}"


def forecast_chart(
    series: Series,
    unit: str,
    events: list[CalendarEvent],
    weeks_back: int = 26,
) -> go.Figure:
    """Measured history (solid) then the Timestral forecast (dashed P50, P10-P90 band)."""
    kind = series.kind
    fmt = ".2f" if kind == "price" else ",.0f"
    actuals = series.actuals[-weeks_back:]
    ax = [date.fromisoformat(a.week_start) for a in actuals]
    ay = [a.value for a in actuals]
    fx = [date.fromisoformat(p.target_week) for p in series.forecast]
    fig = go.Figure()
    if fx:
        # The band and the dashed line start at the last measured point, so the two lines join.
        bx = ax[-1:] + fx
        lead = ay[-1:]
        fig.add_trace(
            go.Scatter(
                x=bx,
                y=lead + [p.p90 for p in series.forecast],
                mode="lines",
                line=dict(width=0),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=bx,
                y=lead + [p.p10 for p in series.forecast],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor=BAND[kind],
                name="Forecast P10 to P90",
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=bx,
                y=lead + [p.p50 for p in series.forecast],
                mode="lines",
                line=dict(color=LINE[kind], width=2.5, dash="dash"),
                name="Forecast (Timestral, P50)",
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fx,
                y=[p.p50 for p in series.forecast],
                mode="markers",
                marker=dict(size=7, color="white", line=dict(color=LINE[kind], width=2)),
                showlegend=False,
                customdata=[[p.p10, p.p90] for p in series.forecast],
                hovertemplate=f"forecast %{{y:{fmt}}} {unit}<br>P10 %{{customdata[0]:{fmt}}} · "
                f"P90 %{{customdata[1]:{fmt}}}<extra></extra>",
            )
        )
    if ax:
        fig.add_trace(
            go.Scatter(
                x=ax,
                y=ay,
                mode="lines",
                line=dict(color=LINE[kind], width=2.5),
                name="Measured",
                hovertemplate=f"measured %{{y:{fmt}}} {unit}<extra></extra>",
            )
        )
    xs = ax + fx
    if xs:
        lo, hi = xs[0], xs[-1] + timedelta(days=6)
        for ev in events:
            start, end = date.fromisoformat(ev.start), date.fromisoformat(ev.end)
            if end < lo or start > hi:
                continue
            fig.add_vrect(x0=start, x1=end, fillcolor=EVENT_FILL, line_width=0, layer="below")
            fig.add_annotation(
                x=start + (end - start) / 2,
                y=1.0,
                yref="y domain",
                text=event_label(ev.event),
                showarrow=False,
                yanchor="bottom",
                font=dict(size=13, color="#8A5A00"),
            )
    fig.update_xaxes(
        tickformat="%b %d",
        tickfont=dict(size=13, color=MUTED),
        showgrid=False,
        showline=True,
        linecolor=AXIS,
    )
    fig.update_yaxes(
        title=dict(text=unit, font=dict(size=13, color=MUTED)),
        tickfont=dict(size=13, color=MUTED),
        gridcolor=GRID,
        zeroline=False,
        rangemode="normal" if kind == "price" else "tozero",
    )
    fig.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=34, b=10),
        font=FONT,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font=dict(color=INK, size=13)),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, x=0, font=dict(size=13)),
    )
    return fig


def staff_chart(weeks: list[dict]) -> go.Figure:
    """Bakehouse hours needed by the sales forecast (dashed = forecast) vs hours available."""
    x = [fr_date(w["target_week"]) if w.get("target_week") else f"W{w['week']}" for w in weeks]
    need = [w["hours_needed_p50"] for w in weeks]
    avail = [w["hours_available"] for w in weeks]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=x,
            y=avail,
            name="Hours available",
            marker=dict(color=NEUTRAL_BAR, cornerradius=4),
            hovertemplate="available %{y:.0f} h<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=need,
            mode="lines+markers",
            name="Hours needed (forecast, P50)",
            line=dict(color=RED, width=2.5, dash="dash"),
            marker=dict(size=7, color="white", line=dict(color=RED, width=2)),
            hovertemplate="needed %{y:.0f} h<extra></extra>",
        )
    )
    fig.update_layout(
        height=280,
        margin=dict(l=10, r=10, t=34, b=10),
        font=FONT,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0, font=dict(size=13)),
        yaxis=dict(gridcolor=GRID, tickfont=dict(size=13, color=MUTED), rangemode="tozero"),
        xaxis=dict(tickfont=dict(size=13, color=MUTED), linecolor=AXIS),
    )
    return fig
