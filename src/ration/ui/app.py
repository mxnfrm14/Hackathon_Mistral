"""RATION dashboard: one Streamlit page on the rounds the backend wrote.

    make ui        # or: uv run streamlit run src/ration/ui/app.py

The screen reads `data/runs/*.json` (written by `ration.agents.round2`) and the stock in
ClickHouse. It never orders anything: approving writes one line to `data/decisions.jsonl`.
Two actions reach the backend, both on an explicit click: "New round" runs the agents
(Mistral and Timestral, costs tokens) and "Save the stock" writes hand-entered counts to
ClickHouse.
"""

from __future__ import annotations

import html
import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from ration.ui.charts import event_label, forecast_chart, fr_date, staff_chart, week_label
from ration.ui.checks import PlanCheck, PlanLine, check_plan
from ration.ui.contract import Brief, RoundRun
from ration.ui.decisions import record_decision
from ration.ui.sources import LoadedRuns, load_runs, runs_dir

log = logging.getLogger("ration.ui")

AGENTS = {
    "yield_finance": ("Yield & Finance", "Savings, cash and budget", "#3AA475"),
    "quality": ("Quality", "Shelf life and waste", "#9734B5"),
    "market": ("Market", "Prices and demand signal", "#0F9BA8"),
    "storage": ("Storage", "Stock and capacity", "#FA500F"),
    "staffing": ("Staffing", "Bakehouse hours", "#1D5FA8"),
}
OTHER_AGENTS = {"events": "Events", "planner": "Planner"}
# label, text color, tint, icon: status never relies on color alone.
VERDICTS = {
    "ACT": ("Act", "#1F7A45", "#E5F4EA", "✓"),
    "WATCH": ("Watch", "#8A5A00", "#FDF1D6", "!"),
    "BLOCKED": ("Blocked", "#B42318", "#FDECEA", "✕"),
    "CALM": ("Calm", "#5C6670", "#EEF0F2", "–"),
}
DECISIONS = {
    "ACT": ("Act now", "#1F7A45", "#E5F4EA"),
    "NO_ACTION": ("Do nothing", "#5C6670", "#EEF0F2"),
}
# Does the Timestral forecast already show the event? label, text color, tint.
CAPTURES = {
    "YES": ("sees it", "#1F7A45", "#E5F4EA"),
    "PARTLY": ("sees part of it", "#8A5A00", "#FDF1D6"),
    "NO": ("misses it", "#B42318", "#FDECEA"),
    "UNKNOWN": ("unknown", "#5C6670", "#EEF0F2"),
}
KINDS = {
    "sales": "Sales",
    "usage": "Ingredient needs",
    "price": "Purchase prices",
    "bake_hours": "Bakehouse hours",
}

CSS = """
<style>

:root {
  --ink: #2B2118; --ink-2: #5C4E42; --muted: #8A7B6D; --line: #E8DFD2; --line-2: #F1EAE0;
  --paper: #FBF7F1; --card: #FFFFFF; --crust: #B4532A; --crust-soft: #F8E9DF;
  --good: #1F7A45; --good-bg: #E5F4EA; --warn: #8A5A00; --warn-bg: #FDF1D6;
  --bad: #B42318; --bad-bg: #FDECEA; --calm: #5C6670; --calm-bg: #EEF0F2;
  --shadow: 0 1px 2px rgba(43,33,24,.05), 0 4px 16px rgba(43,33,24,.06);
}
html, body, .stApp, [class*="css"], .stMarkdown, p, li, label, input, textarea {
  font-family: 'Inter', 'Segoe UI', Arial, sans-serif; font-size: 15px; }
.stApp { background: var(--paper); }
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1560px; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stHeader"] { display: none !important; }
[data-testid="stWidgetLabel"] p, [data-testid="stExpander"] summary p,
[data-testid="stMarkdownContainer"] p, .stButton button p, [data-testid="stCaptionContainer"],
[data-testid="stAlertContainer"] p { font-size: 15px !important; }

/* Top bar */
.r-top { display: flex; align-items: center; justify-content: space-between; gap: 24px;
  padding: 4px 2px 14px; }
.r-brand { display: flex; align-items: center; gap: 14px; }
.r-logo { width: 46px; height: 46px; border-radius: 12px; background: var(--crust);
  display: grid; place-items: center; font-size: 24px; box-shadow: var(--shadow); }
.r-name { font-family: 'Fraunces', Georgia, serif; font-size: 30px; font-weight: 700;
  letter-spacing: .01em; color: var(--ink); line-height: 1; }
.r-tagline { font-size: 14px; color: var(--muted); margin-top: 4px; }
.r-meta { display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  justify-content: flex-end; }
.r-pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px;
  border-radius: 999px; font-size: 13px; font-weight: 600; background: var(--card);
  border: 1px solid var(--line); color: var(--ink-2); }
.r-pill.syn { background: #FFF6DB; border-color: #F2DE9F; color: #7A5300; }
.r-pill.real { background: #E8F1FB; border-color: #C5DAF2; color: #1D4E89; }

/* Scenario switch */
[data-testid="stButtonGroup"] { margin-bottom: 6px; }
[data-testid="stBaseButton-segmented_control"],
[data-testid="stBaseButton-segmented_controlActive"] { min-height: 42px; padding: 0 18px; }
[data-testid="stBaseButton-segmented_control"] p,
[data-testid="stBaseButton-segmented_controlActive"] p { font-size: 15px !important;
  font-weight: 600; }

/* Hero */
.r-hero { display: grid; grid-template-columns: 1fr auto; gap: 24px; align-items: end;
  background: var(--card); border: 1px solid var(--line); border-radius: 18px;
  padding: 22px 28px; box-shadow: var(--shadow); margin: 6px 0 18px; }
.r-eyebrow { font-size: 12px; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
  color: var(--crust); }
.r-hero h1 { font-family: 'Fraunces', Georgia, serif !important; font-size: 40px !important;
  font-weight: 700 !important; color: var(--ink) !important; margin: 6px 0 4px !important;
  padding: 0 !important; line-height: 1.1 !important; }
.r-hero .r-sub { font-size: 16px; color: var(--ink-2); }
.r-kpis { display: flex; gap: 12px; }
.r-kpi { background: var(--paper); border: 1px solid var(--line); border-radius: 14px;
  padding: 12px 18px; min-width: 150px; }
.r-kpi span { display: block; font-size: 12px; font-weight: 600; color: var(--muted);
  text-transform: uppercase; letter-spacing: .06em; }
.r-kpi b { display: block; font-size: 26px; font-weight: 800; color: var(--ink); margin-top: 2px;
  font-variant-numeric: tabular-nums; }

/* Section titles */
.r-sec { display: flex; align-items: baseline; gap: 12px; margin: 28px 0 12px; }
.r-sec .n { font-family: 'Fraunces', Georgia, serif; font-size: 15px; font-weight: 700;
  color: var(--crust); background: var(--crust-soft); border-radius: 8px; padding: 2px 9px; }
.r-sec h2 { font-family: 'Fraunces', Georgia, serif !important; font-size: 24px !important;
  font-weight: 700 !important; color: var(--ink) !important; margin: 0 !important;
  padding: 0 !important; }
.r-sec .d { font-size: 14px; color: var(--muted); }

/* Panels (bordered Streamlit containers) */
[class*="st-key-panel"] { background: var(--card); border: 1px solid var(--line) !important;
  border-radius: 18px !important; box-shadow: var(--shadow); padding: 8px 12px; }

/* Agent cards */
.r-card { background: var(--card); border: 1px solid var(--line); border-radius: 16px;
  padding: 16px 18px; height: 100%; box-shadow: var(--shadow); position: relative;
  overflow: hidden; }
.r-card::before { content: ""; position: absolute; inset: 0 0 auto 0; height: 4px;
  background: var(--c); }
.r-card .r-who { display: flex; align-items: center; gap: 10px; }
.r-card .r-dot { width: 10px; height: 10px; border-radius: 50%; background: var(--c); }
.r-card h3 { font-size: 18px !important; font-weight: 700 !important; margin: 0 !important;
  padding: 0 !important; color: var(--ink) !important; }
.r-card .r-role { font-size: 13px; color: var(--muted); margin: 2px 0 12px 20px; }
.r-verdict { display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px;
  border-radius: 999px; font-size: 14px; font-weight: 700; color: var(--fg);
  background: var(--bg); }
.r-confrow { display: flex; align-items: center; gap: 10px; margin: 10px 0 8px; font-size: 13px;
  color: var(--muted); }
.r-bar { flex: 1; height: 6px; border-radius: 99px; background: var(--line-2); overflow: hidden; }
.r-bar i { display: block; height: 100%; background: var(--c); border-radius: 99px; }
.r-num { display: flex; justify-content: space-between; gap: 8px; font-size: 14px;
  color: var(--ink-2);
  border-top: 1px solid var(--line-2); padding: 7px 0; }
.r-num b { font-size: 15px; color: var(--ink); white-space: nowrap;
  font-variant-numeric: tabular-nums; }
.r-alert { background: var(--bad-bg); color: var(--bad); font-weight: 600; font-size: 14px;
  border-radius: 10px; padding: 8px 10px; margin-top: 10px; }
.r-why { font-size: 14px; color: var(--ink-2); margin-top: 10px; line-height: 1.45; }

/* Recommendation */
.r-dec { background: var(--card); border: 1px solid var(--line); border-left: 8px solid var(--c);
  border-radius: 18px; padding: 22px 26px; box-shadow: var(--shadow); height: 100%; }
.r-dec .r-code { display: inline-block; font-size: 12px; font-weight: 700; letter-spacing: .1em;
  color: var(--c); background: var(--cbg); border-radius: 6px; padding: 3px 8px; }
.r-dec .r-label { font-family: 'Fraunces', Georgia, serif; font-size: 40px; font-weight: 700;
  line-height: 1.1; color: var(--ink); margin-top: 8px; }
.r-dec .r-rat { font-size: 17px; color: var(--ink-2); margin-top: 10px; line-height: 1.5; }
.r-gain { background: var(--card); border: 1px solid var(--line); border-radius: 18px;
  padding: 22px 24px; height: 100%; box-shadow: var(--shadow); }
.r-gain .r-ic { font-size: 13px; color: var(--muted); font-weight: 600; text-transform: uppercase;
  letter-spacing: .06em; }
.r-gain .r-big { font-size: 42px; font-weight: 800; color: var(--good); margin: 4px 0;
  font-variant-numeric: tabular-nums; }
.r-gain .r-range { font-size: 14px; color: var(--ink-2); }
.r-calm { text-align: center; padding: 44px 12px; background: var(--card);
  border: 2px dashed var(--line); border-radius: 18px; }
.r-calm .t { font-family: 'Fraunces', Georgia, serif; font-size: 34px; font-weight: 700;
  color: var(--ink); }
.r-calm .s { font-size: 16px; color: var(--muted); margin-top: 6px; }

/* Banners */
.r-red, .r-green { border-radius: 14px; padding: 12px 18px; font-size: 15px; margin: 4px 0 10px;
  display: flex; gap: 12px; align-items: flex-start; }
.r-red { background: var(--bad-bg); border: 1px solid #F4C7C2; color: #7A1A12; font-weight: 600; }
.r-green { background: var(--good-bg); border: 1px solid #BFE3CB; color: #145530;
  font-weight: 600; }
.r-red .ic, .r-green .ic { font-size: 18px; line-height: 1.2; }

/* Plan table */
.r-table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 15px;
  background: var(--card); border: 1px solid var(--line); border-radius: 16px; overflow: hidden;
  box-shadow: var(--shadow); font-variant-numeric: tabular-nums; }
.r-table th { text-align: right; color: var(--muted); font-weight: 600; font-size: 12px;
  text-transform: uppercase; letter-spacing: .06em; padding: 12px 14px; background: #FAF5EE;
  border-bottom: 1px solid var(--line); }
.r-table td { text-align: right; padding: 10px 14px; border-bottom: 1px solid var(--line-2);
  color: var(--ink); }
.r-table td:first-child, .r-table th:first-child { text-align: left; }
.r-table tr:last-child td { border-bottom: none; }
.r-table tr.r-total td { font-weight: 800; background: #FAF5EE; border-top: 1px solid var(--line); }
.r-table td.r-bad { color: var(--bad); font-weight: 800; }

/* Widgets */
.stButton button { min-height: 46px; border-radius: 12px; font-weight: 600; }
[data-testid="stExpander"] details { background: var(--card); border-radius: 14px;
  border: 1px solid var(--line); }
[data-testid="stSlider"] { background: var(--card); border: 1px solid var(--line);
  border-radius: 14px; padding: 8px 14px 4px; }

.r-foot { font-size: 13px; color: var(--muted); border-top: 1px solid var(--line);
  padding-top: 14px;
  margin-top: 32px; line-height: 1.6; }
.r-foot code { font-size: 12px; background: var(--line-2); }
.r-foot a { color: var(--crust); font-weight: 600; text-decoration: none; }
/* Provenance row */
.r-prov { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin: -6px 0 6px; }
.r-provlabel { font-size: 12px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
  color: var(--muted); margin-right: 4px; }
.r-pill.syn, .r-pill.real { cursor: help; }
</style>
"""


def esc(text: object) -> str:
    return html.escape(str(text))


def num(value: float | str | None, decimals: int = 0) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, str):
        return value
    return f"{value:,.{decimals}f}"


def eur(value: float | None, decimals: int = 0) -> str:
    return "n/a" if value is None else f"€{num(value, decimals)}"


def with_unit(value: float | str | None, unit: str) -> str:
    if value is None:
        return "n/a"
    text = num(value, 0 if isinstance(value, str) or abs(value) >= 100 or value % 1 == 0 else 2)
    if unit in ("€", "EUR", "eur"):
        return f"€{text}"
    if unit == "%":
        return f"{text}%"
    return f"{text} {unit}" if unit else text


def pretty(name: str | None) -> str:
    return (name or "").replace("_", " ")


@st.cache_data(show_spinner=False)
def cached_runs(directory: str) -> LoadedRuns:
    return load_runs(Path(directory))


@st.cache_data(show_spinner=False, ttl=60)
def cached_stock() -> dict[str, dict]:
    """Stock as ClickHouse knows it right now (hand-entered counts, else fictional)."""
    from ration.agents.store import current_stock_levels

    return {
        name: {"kg": row["kg"], "is_fictional": row["is_fictional"], "source": row["source"]}
        for name, row in current_stock_levels().items()
    }


# --------------------------------------------------------------------------- sections


def section(n: int, title: str, desc: str = "") -> None:
    d = f'<span class="d">{esc(desc)}</span>' if desc else ""
    st.markdown(
        f'<div class="r-sec"><span class="n">{n}</span><h2>{esc(title)}</h2>{d}</div>',
        unsafe_allow_html=True,
    )


def top_bar() -> None:
    st.markdown(
        """<div class="r-top"><div class="r-brand"><div class="r-logo">🥐</div>
        <div><div class="r-name">RATION</div>
        <div class="r-tagline">Purchasing and staffing copilot for the bakery · the agents
        advise, you decide</div></div></div>
        <div class="r-meta"><span class="r-pill">Source: pipeline runs · ClickHouse</span>
        </div></div>""",
        unsafe_allow_html=True,
    )


def launch_panel(empty: bool) -> None:
    """Run a new round from the screen. It is the only place the UI spends tokens."""
    label = "Run the first round" if empty else "New round"
    with st.popover(label, type="primary" if empty else "secondary"):
        st.markdown(
            "Runs six agents, then the planner, on the bakery data in ClickHouse and on the "
            "forecasts the latest round 1 stored. **It calls Mistral (about $0.30, up to ten "
            "minutes).** Timestral is not called again. Nothing is ordered."
        )
        live = st.checkbox(
            "Forecast again with Timestral instead (needs the Timestral API)", value=False
        )
        day = None
        if live and not st.checkbox("Decide for the Monday after the last known sale", value=True):
            day = st.date_input("Decision date (a Monday)", format="YYYY-MM-DD")
        if st.button("Run the round", type="primary", key="launch"):
            try:
                from ration.agents.round2.launch import (
                    decision_instant,
                    launch_from_round1,
                    launch_round,
                )

                with st.spinner("The agents are working. This takes several minutes."):
                    if live:
                        result, _ = launch_round(
                            decision_instant(day) if day else None, clickhouse=True
                        )
                    else:
                        result, _ = launch_from_round1(clickhouse=True)
            except Exception as exc:  # noqa: BLE001 - shown to the operator, logged in full
                from ration.agents.round2.launch import failure_reason

                log.exception("round failed")
                st.error(f"The round failed: {failure_reason(exc)}")
                return
            cached_runs.clear()
            # Not "run_id" itself: that key belongs to the round picker, which is already on
            # the page, and Streamlit refuses to change a widget's key after it is drawn.
            st.session_state["new_run_id"] = result.run_id
            st.rerun()


def run_picker(loaded: LoadedRuns) -> RoundRun:
    ids = list(loaded.runs)
    fresh = st.session_state.pop("new_run_id", None)  # a round just launched from this screen
    if fresh in ids:
        st.session_state["run_id"] = fresh
    if st.session_state.get("run_id") not in ids:
        st.session_state["run_id"] = ids[0]

    def fmt(run_id: str) -> str:
        r = loaded.runs[run_id]
        action = DECISIONS[r.plan.decision][0]
        return f"Decision of {fr_date(r.run_date)}, {r.run_date[:4]} · {action} · {run_id[-8:]}"

    left, right = st.columns([5, 1], vertical_alignment="bottom")
    left.selectbox("Round", ids, format_func=fmt, key="run_id")
    with right:
        launch_panel(empty=False)
    return loaded.runs[st.session_state["run_id"]]


def short_status(provenance: str) -> str:
    """'FICTIONAL (initial stock...)' -> 'FICTIONAL'. The full text stays in the tooltip."""
    return provenance.split(":")[0].split("(")[0].split(" for ")[0].strip()


def header(run: RoundRun) -> None:
    plan = run.plan
    label = DECISIONS[plan.decision][0]
    purchases = [r for r in plan.recommendations if r.kind == "PURCHASE"]
    cost = sum(r.estimated_cost_eur or 0.0 for r in purchases)
    hours = sum(r.quantity for r in plan.recommendations if r.kind == "STAFFING")
    run_cost = "n/a" if run.cost_usd is None else f"${num(run.cost_usd, 2)}"
    pills = "".join(
        f'<span class="r-pill {"real" if k not in run.not_real() else "syn"}" '
        f'title="{esc(v)}">{esc(k.capitalize())}: {esc(short_status(v))}'
        "</span>"
        for k, v in run.provenance.items()
    )
    st.markdown(
        f"""<div class="r-hero"><div>
        <div class="r-eyebrow">Decision of {esc(fr_date(run.run_date))}, {run.run_date[:4]}
        · {run.forecasts.horizon_weeks}-week horizon · {esc(run.status)}</div>
        <h1>{esc(label)}</h1>
        <div class="r-sub">{esc(plan.summary)}</div></div>
        <div class="r-kpis">
        <div class="r-kpi"><span>Purchases</span><b>{eur(cost) if purchases else "none"}</b></div>
        <div class="r-kpi"><span>Extra staff</span><b>{num(hours)} h</b></div>
        <div class="r-kpi"><span>Run cost</span><b>{run_cost}</b></div>
        </div></div>
        <div class="r-prov"><span class="r-provlabel">Data behind this run</span>{pills}</div>""",
        unsafe_allow_html=True,
    )
    for name, err in run.errors.items():
        if name == "planner_retry":
            st.info(f"The planner needed a second attempt ({err[:120]}).")
            continue
        st.markdown(
            f'<div class="r-red"><span class="ic">⚠</span><div>{esc(agent_name(name))} agent '
            f"failed: {esc(err[:200])}</div></div>",
            unsafe_allow_html=True,
        )


def agent_name(agent: str) -> str:
    return AGENTS.get(agent, (OTHER_AGENTS.get(agent, pretty(agent).capitalize()),))[0]


def events_section(run: RoundRun) -> None:
    note = run.events_note
    section(1, "Events ahead", "Read first: every agent gets this note before it starts.")
    if note is None:
        st.markdown(
            '<div class="r-red"><span class="ic">⚠</span><div>The events agent failed: events '
            "were not analysed. Calendar events in the horizon: "
            + esc(", ".join(event_label(e.event) for e in run.catalog.events_in_horizon) or "none")
            + "</div></div>",
            unsafe_allow_html=True,
        )
        return
    if not note.events:
        st.markdown(f'<div class="r-why">{esc(note.summary)}</div>', unsafe_allow_html=True)
        return
    cols = st.columns(min(4, len(note.events)), gap="small")
    for i, ev in enumerate(note.events):
        vlabel, fg, bg = CAPTURES.get(ev.forecast_captures_it, CAPTURES["UNKNOWN"])
        when = "now" if ev.weeks_until_start <= 0 else f"in {ev.weeks_until_start} wk"
        nums = "".join(
            f'<div class="r-num"><span>{esc(k.label)}</span>'
            f"<b>{esc(with_unit(k.value, k.unit))}</b></div>"
            for k in ev.measured_effect[:2]
        )
        items = ", ".join(run.label(x) for x in ev.affected_items[:4])
        cols[i % len(cols)].markdown(
            f'<div class="r-card" style="--c:#D69E2E"><div class="r-who"><span class="r-dot">'
            f"</span><h3>{esc(event_label(ev.event))}</h3></div>"
            f'<div class="r-role">{esc(fr_date(ev.start))} to {esc(fr_date(ev.end))} · {when}'
            f'</div><span class="r-verdict" style="--fg:{fg};--bg:{bg}">Forecast: {vlabel}</span>'
            f'{nums}<div class="r-why">{esc(ev.expected_effect)}</div>'
            + (
                f'<div class="r-role" style="margin:8px 0 0">Affects: {esc(items)}</div>'
                if items
                else ""
            )
            + "</div>",
            unsafe_allow_html=True,
        )
    st.markdown(f'<div class="r-why">{esc(note.summary)}</div>', unsafe_allow_html=True)


def forecast_section(run: RoundRun) -> None:
    section(2, "The forecasts", "Solid line: measured. Dashed line: Timestral forecast.")
    kinds = [k for k in KINDS if run.items(k)]
    if not kinds:
        st.warning("This run holds no forecast.")
        return
    with st.container(border=True, key="panel_fan"):
        left, right = st.columns([2, 3])
        kind = (
            left.segmented_control(
                "Series",
                kinds,
                default=kinds[0],
                format_func=lambda k: KINDS[k],
                key=f"{run.run_id}_kind",
                label_visibility="collapsed",
            )
            or kinds[0]
        )
        item = right.selectbox(
            "Item",
            run.items(kind),
            format_func=run.label,
            key=f"{run.run_id}_{kind}_item",
            label_visibility="collapsed",
        )
        series = run.series(kind, item)
        if series is None:
            return
        st.plotly_chart(
            forecast_chart(series, run.unit(kind, item), run.catalog.events_in_horizon),
            config={"displayModeBar": False},
            key=f"{run.run_id}_{kind}_{item}_chart",
        )
        source = run.provenance.get(kind, "")
        st.caption(
            f"Measured data: {source}. Forecast issued {series.issued_at[:16].replace('T', ' ')}"
            f" UTC by {series.model} ({series.model_size}), from data known at that instant only."
        )
    if run.forecasts.errors:
        with st.expander(f"Series with no forecast ({len(run.forecasts.errors)})"):
            for key, err in run.forecasts.errors.items():
                st.markdown(f"**{key}** : {err}")


def brief_numbers(run: RoundRun, brief: Brief) -> list[tuple[str, str]]:
    rows = [
        (
            f"{pretty(m.metric).capitalize()}" + (f" · {run.label(m.item)}" if m.item else ""),
            with_unit(m.value, m.unit),
        )
        for m in brief.metrics_chosen
        if m.value is not None
    ]
    if not rows:
        rows = [
            (k.label, with_unit(k.value, k.unit)) for f in brief.findings for k in f.key_numbers
        ]
    return rows[:3]


def brief_card(run: RoundRun, agent: str) -> str:
    name, role, color = AGENTS[agent]
    head = (
        f'<div class="r-card" style="--c:{color}"><div class="r-who"><span class="r-dot"></span>'
        f'<h3>{name}</h3></div><div class="r-role">{role}</div>'
    )
    brief = run.briefs.get(agent)
    if brief is None:
        return (
            head + '<div class="r-alert">⚠ Brief missing (agent failed): '
            "the plan was flagged for review.</div></div>"
        )
    vlabel, fg, bg, icon = VERDICTS[brief.verdict]
    conf = round(brief.confidence * 100)
    nums = "".join(
        f'<div class="r-num"><span>{esc(label)}</span><b>{esc(value)}</b></div>'
        for label, value in brief_numbers(run, brief)
    )
    alert = f'<div class="r-alert">⚠ {esc(brief.alert)}</div>' if brief.alert else ""
    why = f'<div class="r-why">{esc(brief.rationale)}</div>' if brief.rationale else ""
    return (
        head + f'<span class="r-verdict" style="--fg:{fg};--bg:{bg}">{icon} {vlabel}</span>'
        f'<div class="r-confrow">Confidence<div class="r-bar"><i style="width:{conf}%"></i></div>'
        f"<b>{conf}%</b></div>{nums}{alert}{why}</div>"
    )


def briefs_section(run: RoundRun) -> None:
    section(3, "The five audits", "Each specialist chooses its metrics. None of them decides.")
    cols = st.columns(len(AGENTS), gap="small")
    for col, agent in zip(cols, AGENTS, strict=True):
        col.markdown(brief_card(run, agent), unsafe_allow_html=True)
    with st.expander("Which metrics each agent chose, and why"):
        for agent in AGENTS:
            brief = run.briefs.get(agent)
            if brief is None:
                continue
            st.markdown(f"**{AGENTS[agent][0]}**")
            for m in brief.metrics_chosen:
                item = f" ({run.label(m.item)})" if m.item else ""
                value = f" = {with_unit(m.value, m.unit)}" if m.value is not None else ""
                st.markdown(f"- `{m.metric}`{item}{value} : {m.why}")
            for f in brief.findings:
                st.markdown(f"- {VERDICTS[f.verdict][0]} on {run.label(f.item)} : {f.note}")
            for e in brief.events_considered:
                st.markdown(f"- {event_label(e.event)} : {e.impact}")


def plan_section(run: RoundRun) -> tuple[list[PlanLine], PlanCheck]:
    plan = run.plan
    section(4, "The plan", "Written by the planner, pending your approval. Untick or edit a line.")
    recs = plan.recommendations
    table = pd.DataFrame(
        {
            "Keep": [True] * len(recs),
            "Priority": [r.priority.capitalize() for r in recs],
            "Type": ["Purchase" if r.kind == "PURCHASE" else "Staffing" for r in recs],
            "Item": [run.label(r.item) if r.kind == "PURCHASE" else "Extra staff" for r in recs],
            "Quantity": [r.quantity for r in recs],
            "Unit": [r.unit for r in recs],
            "Ready for": [week_label(week_series(run), r.week) for r in recs],
            "Est. cost (€)": [r.estimated_cost_eur for r in recs],
            "What to do": [r.action for r in recs],
        }
    )
    edited = st.data_editor(
        table,
        hide_index=True,
        width="stretch",
        disabled=[c for c in table.columns if c not in ("Keep", "Quantity")],
        column_config={
            "Quantity": st.column_config.NumberColumn(min_value=0.0, format="%.0f"),
            "Est. cost (€)": st.column_config.NumberColumn(format="%.0f"),
            "What to do": st.column_config.TextColumn(width="large"),
        },
        key=f"{run.run_id}_plan",
    )
    lines = [
        PlanLine(rec, bool(edited["Keep"].iloc[i]), float(edited["Quantity"].iloc[i] or 0.0))
        for i, rec in enumerate(recs)
    ]
    check = check_plan(run, lines)
    kept = [ln for ln in lines if ln.kept and ln.qty > 0]
    cost_note = f" · {check.uncosted} line(s) without a cost estimate" if check.uncosted else ""
    st.caption(
        f"{len(kept)} of {len(lines)} lines kept · estimated cost {eur(check.total_cost_eur)}"
        f"{cost_note} · extra staff {num(check.staff_hours)} h"
    )
    with st.expander("Why each line"):
        for r in recs:
            who = ", ".join(agent_name(a) for a in r.supporting_agents) or "no agent named"
            event = f" · {event_label(r.related_event)}" if r.related_event else ""
            st.markdown(f"**{run.label(r.item)}**{event} : {r.rationale} *(backed by {who})*")
    return lines, check


def week_series(run: RoundRun):
    """Any forecast series of the run: they all share the same target weeks."""
    return run.forecasts.series[0] if run.forecasts.series else None


def plan_notes(run: RoundRun, check: PlanCheck | None) -> None:
    plan = run.plan
    notes = list(plan.guard_notes) + (list(check.warnings) if check else [])
    if notes:
        st.markdown(
            '<div class="r-red"><span class="ic">⚠</span><div>To review before approving:<br>'
            + "<br>".join(f"• {esc(n)}" for n in notes)
            + "</div></div>",
            unsafe_allow_html=True,
        )
    elif check is not None:
        st.markdown(
            '<div class="r-green"><span class="ic">✓</span><div>No guard raised: the plan fits '
            "the free storage and the cash available.</div></div>",
            unsafe_allow_html=True,
        )
    if plan.rejected_alternatives:
        with st.expander(f"Rejected alternatives ({len(plan.rejected_alternatives)})"):
            for alt in plan.rejected_alternatives:
                st.markdown(f"**{alt.option}** : {alt.reason}")
    if plan.watch_list:
        with st.expander(f"Watch list ({len(plan.watch_list)})"):
            for w in plan.watch_list:
                st.markdown(f"- {w}")


def stock_section(run: RoundRun) -> None:
    section(5, "Stock and capacity", "What the run saw. Enter a real count to replace it.")
    facts = run.facts.get("ingredients") or {}
    rows = []
    for s in run.catalog.stock:
        ing = run.ingredient(s.ingredient)
        unit = (ing.unit if ing else "") or "kg"
        need = (facts.get(s.ingredient) or {}).get("need_vs_stock") or {}
        price = (facts.get(s.ingredient) or {}).get("price_trend") or {}
        last_price = price.get("last_price_eur")
        tag = ' <span class="r-pill syn">fictional</span>' if s.is_fictional else ""
        rows.append(
            f"<tr><td>{esc(run.label(s.ingredient))}{tag}</td>"
            f"<td>{num(s.quantity)} {unit}</td>"
            f"<td>{num(need.get('need_p50_horizon'))} {unit}</td>"
            f"<td>{num(need.get('need_p90_horizon'))} {unit}</td>"
            f"<td>{num(need.get('to_buy_p50'))} {unit}</td>"
            f"<td>{'n/a' if last_price is None else f'€{num(last_price, 2)}/{unit}'}</td></tr>"
        )
    left, right = st.columns([3, 2], gap="medium")
    left.markdown(
        '<table class="r-table"><tr><th>Ingredient</th><th>Stock at the run</th>'
        f"<th>Need over {run.forecasts.horizon_weeks} wks (P50)</th><th>Need (P90)</th>"
        "<th>To buy (P50)</th><th>Last price</th></tr>" + "".join(rows) + "</table>",
        unsafe_allow_html=True,
    )
    zones = run.facts.get("zones") or {}
    zone_rows = "".join(
        f"<tr><td>{esc(z.capitalize())}</td><td>{num(v.get('used_kg'))} kg</td>"
        f"<td>{num(v.get('capacity_kg'))} kg</td>"
        f'<td class="{"r-bad" if (v.get("fill_pct") or 0) > 90 else ""}">'
        f"{num(v.get('fill_pct'))}%</td></tr>"
        for z, v in zones.items()
    )
    right.markdown(
        '<table class="r-table"><tr><th>Storage</th><th>Used</th><th>Capacity</th><th>Fill</th>'
        f"</tr>{zone_rows}</table>",
        unsafe_allow_html=True,
    )
    staff = run.facts.get("staff") or {}
    if staff.get("weeks"):
        with st.container(border=True, key="panel_staff"):
            st.plotly_chart(
                staff_chart(staff["weeks"]),
                config={"displayModeBar": False},
                key=f"{run.run_id}_staff",
            )
            st.caption(
                f"Bakehouse hours. Staff: {run.provenance.get('staff', 'unknown')}. "
                f"Gap over the horizon (P50): {num(staff.get('total_gap_hours_p50'))} h."
            )
    stock_editor(run)


def stock_editor(run: RoundRun) -> None:
    # Off by default: the stock is read from ClickHouse only when the baker asks for it.
    if not st.toggle(
        "Enter today's stock (replaces the fictional stock for the next rounds)", key="stock_on"
    ):
        return
    with st.container(border=True, key="panel_stock"):
        try:
            current = cached_stock()
        except Exception:  # noqa: BLE001 - ClickHouse unreachable: the rest of the page still works
            log.exception("could not read the stock")
            st.warning("ClickHouse is unreachable: the stock cannot be read or saved right now.")
            return
        names = list(current)
        table = pd.DataFrame(
            {
                "Ingredient": [run.label(n) for n in names],
                "Stock (kg)": [current[n]["kg"] for n in names],
                "Status": [
                    "fictional" if current[n]["is_fictional"] else "entered by hand" for n in names
                ],
            }
        )
        edited = st.data_editor(
            table,
            hide_index=True,
            width="stretch",
            disabled=["Ingredient", "Status"],
            column_config={
                "Stock (kg)": st.column_config.NumberColumn(min_value=0.0, format="%.1f")
            },
            key="stock_editor",
        )
        changed = {
            n: float(edited["Stock (kg)"].iloc[i])
            for i, n in enumerate(names)
            if pd.notna(edited["Stock (kg)"].iloc[i])
            and abs(float(edited["Stock (kg)"].iloc[i]) - current[n]["kg"]) > 1e-9
        }
        confirm_all = st.checkbox(
            "Also confirm the unchanged lines as counted today", key="stock_confirm_all"
        )
        if confirm_all:
            changed = {
                n: float(edited["Stock (kg)"].iloc[i])
                for i, n in enumerate(names)
                if pd.notna(edited["Stock (kg)"].iloc[i])
            }
        if st.button("Save the stock", disabled=not changed, key="stock_save"):
            try:
                from ration.agents.store import write_stock_levels

                written = write_stock_levels(changed, source="entered by hand (dashboard)")
            except Exception:  # noqa: BLE001
                log.exception("could not save the stock")
                st.error("The stock could not be saved. Details are in the console.")
                return
            cached_stock.clear()
            st.session_state.pop("stock_editor", None)
            st.session_state["stock_saved"] = written
            st.rerun()
        if st.session_state.pop("stock_saved", None):
            st.success("Stock saved to ClickHouse. The next round will use it.")
        st.caption(
            "A count is stamped with the time it is saved: a round only uses it if its "
            "decision date is later."
        )


def decision_section(run: RoundRun, lines: list[PlanLine], check: PlanCheck) -> None:
    section(6, "Your decision", "Nothing is ordered. Approving only writes a log line.")
    done_key = f"{run.run_id}_done"
    if st.session_state.get(done_key):
        row = st.session_state[done_key]
        verb = "approved" if row["status"] == "APPROVED" else "rejected"
        extra = " (modified plan)" if row["modified"] and row["status"] == "APPROVED" else ""
        st.success(
            f"Plan {verb}{extra} by {row['approved_by']}, saved to data/decisions.jsonl. "
            "No order was placed, nobody was contacted."
        )
        if st.button("Clear", key=f"{run.run_id}_undo"):
            st.session_state.pop(done_key)
            st.rerun()
        return

    who, note = st.columns([1, 2])
    approved_by = who.text_input("Approved by", value="The baker", key=f"{run.run_id}_who")
    note_txt = note.text_input(
        "Note", value="", key=f"{run.run_id}_note", placeholder="Why you approve, modify or reject"
    )
    modified = any(ln.modified for ln in lines)
    nothing_left = not any(ln.kept and ln.qty > 0 for ln in lines)
    b1, b2, b3 = st.columns(3)
    approve = b1.button(
        "Approve the plan",
        type="primary",
        disabled=modified or nothing_left,
        key=f"{run.run_id}_approve",
        width="stretch",
    )
    approve_mod = b2.button(
        "Approve my modified plan",
        disabled=not modified or nothing_left,
        key=f"{run.run_id}_approve_mod",
        width="stretch",
    )
    reject = b3.button("Reject", key=f"{run.run_id}_reject", width="stretch")
    if approve or approve_mod or reject:
        try:
            row = record_decision(
                run=run,
                lines=lines,
                status="REJECTED" if reject else "APPROVED",
                approved_by=approved_by.strip() or "anonymous",
                note=note_txt.strip(),
                warnings=list(run.plan.guard_notes) + list(check.warnings),
            )
        except OSError:
            log.exception("could not write the decision")
            st.error("The decision could not be saved (data/decisions.jsonl).")
            return
        st.session_state[done_key] = row
        st.rerun()


def footer(run: RoundRun) -> None:
    traces = []
    for agent, meta in run.agents.items():
        if meta.trace_url:
            link = f'<a href="{esc(meta.trace_url)}" target="_blank">{esc(agent_name(agent))}</a>'
            traces.append(link)
        elif meta.trace_id:
            traces.append(f"{esc(agent_name(agent))} <code>{esc(meta.trace_id)}</code>")
    trace_txt = " · ".join(traces) if traces else "no trace for this run"
    st.markdown(
        f'<div class="r-foot">Run <code>{esc(run.run_id)}</code> · Langfuse traces: {trace_txt}'
        "<br><b>No action without human approval.</b> RATION recommends, the baker decides. "
        "Nothing is ordered or sent to a supplier.</div>",
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------------------ page


def render() -> None:
    loaded = cached_runs(str(runs_dir()))
    top_bar()
    for n in loaded.notices:
        st.info(n)
    if not loaded.runs:
        st.markdown(
            '<div class="r-calm"><div class="t">No round yet.</div>'
            f'<div class="s">Nothing was found in {esc(loaded.runs_dir)}. Run a round on the '
            "bakery data to see forecasts, audits and a plan here "
            "(or <code>make agents</code> in a terminal).</div></div>",
            unsafe_allow_html=True,
        )
        launch_panel(empty=True)
        return
    run = run_picker(loaded)
    header(run)
    events_section(run)
    forecast_section(run)
    briefs_section(run)

    if run.plan.decision == "NO_ACTION" or not run.plan.recommendations:
        section(4, "The plan", "Nothing to approve.")
        st.markdown(
            '<div class="r-calm"><div class="t">The signal is calm. Buy and staff as usual.</div>'
            f'<div class="s">{esc(run.plan.summary)}</div></div>',
            unsafe_allow_html=True,
        )
        plan_notes(run, None)
        stock_section(run)
        footer(run)
        return

    lines, check = plan_section(run)
    plan_notes(run, check)
    stock_section(run)
    decision_section(run, lines, check)
    footer(run)


def main() -> None:
    st.set_page_config(
        page_title="RATION", page_icon="🥐", layout="wide", initial_sidebar_state="collapsed"
    )
    st.markdown(CSS, unsafe_allow_html=True)
    try:
        render()
    except Exception:  # noqa: BLE001 - the jury must never see a stack trace
        log.exception("UI error")
        st.error("This screen could not be displayed. Details are in the console.")


main()
