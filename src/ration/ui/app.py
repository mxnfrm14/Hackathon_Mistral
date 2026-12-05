"""RATION demo screen: one Streamlit page, built for a 16:9 projector.

    make ui                                   # frozen demo runs (default, no key needed)
    uv run streamlit run src/ration/ui/app.py -- --backend   # runs written by the pipeline

The UI only reads results. It never runs the pipeline, never calls an LLM, and
never orders anything: approving writes one line to ``data/decisions.jsonl``.
"""

from __future__ import annotations

import argparse
import html
import logging
import os
import sys

import streamlit as st

from ration.ui.charts import fan_chart, fr_date, stock_chart, week_label
from ration.ui.contract import AgentBrief, DemoRun
from ration.ui.decisions import record_decision
from ration.ui.sources import LoadedRuns, load_runs
from ration.ui.validators import PlanCheck, check_plan

log = logging.getLogger("ration.ui")

AGENTS = {
    "yield": ("Yield", "Savings from buying early", "#3AA475"),
    "quality": ("Quality", "Shelf life and waste", "#9734B5"),
    "storage": ("Storage", "Stock and capacity", "#FA500F"),
    "market": ("Market", "Price signal reliability", "#0F9BA8"),
}
OTHER_AGENTS = {"staffing": "Staffing", "contrarian": "Contrarian", "planner": "Planner"}
VERDICTS = {
    "BUY_FAVORABLE": ("Favorable", "#1A7F37"),
    "BUY_RISKY": ("Risky", "#9A6700"),
    "BLOCKED": ("Blocked", "#D1242F"),
    "CALM": ("Calm", "#6E7781"),
}
DECISIONS = {
    "BUY_NOW": ("Buy now", "#1A7F37"),
    "STAGGER": ("Stagger purchases", "#0969DA"),
    "ESCALATE": ("Escalate", "#D1242F"),
    "NO_ACTION": ("Do nothing", "#6E7781"),
}
VALIDATOR_NAMES = {
    "shelf_life_gate": "Shelf life",
    "storage_cap": "Capacity",
    "size_cap": "Size cap",
    "price_sanity": "Price sanity",
    "product_params": "Product parameters",
}
SCENARIO_LABELS = {
    "fete": "1 · Holiday peak",
    "refus": "2 · The refusal",
    "silence": "3 · The silence",
}
SLIDER_STEP = 10

CSS = """
<style>
/* Compact sizes, readable on a 16:9 screen. */
html, body, [class*="css"], .stMarkdown, p, li, label, input, textarea { font-size: 15px; }
.block-container { padding-top: 1rem; padding-bottom: 1rem; max-width: 1600px; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"] { display: none !important; }
h1 { font-size: 32px !important; margin: 0 !important; padding: 0 !important; }
h2 { font-size: 22px !important; margin-top: 0.8rem !important; padding-bottom: .3rem !important; }
[data-testid="stWidgetLabel"] p, [data-testid="stExpander"] summary p,
[data-testid="stMarkdownContainer"] p, .stButton button p,
[data-testid="stBaseButton-segmented_control"] p,
[data-testid="stBaseButton-segmented_controlActive"] p, [data-testid="stCaptionContainer"],
[data-testid="stAlertContainer"] p { font-size: 15px !important; }
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBar"] { font-size: 14px !important; }
[data-testid="stTextInputRootElement"] input { font-size: 15px !important; }
.stButton button { min-height: 44px; }
.r-head { display: flex; align-items: center; justify-content: space-between; gap: 24px; }
.r-sub { font-size: 18px; color: #424A53; }
.r-tag { display: inline-block; padding: 4px 12px; border-radius: 6px; font-size: 14px;
  font-weight: 600; }
.r-cost { text-align: right; font-size: 14px; color: #424A53; }
.r-cost b { display: block; font-size: 26px; color: #1F2328; }
.r-card { border: 1px solid #D0D7DE; border-top: 8px solid var(--c); border-radius: 10px;
  padding: 14px 16px; height: 100%; background: white; }
.r-card h3 { font-size: 20px; margin: 0; padding: 0; color: var(--c); }
.r-card .r-role { font-size: 14px; color: #6E7781; margin-bottom: 6px; }
.r-badge { display: inline-block; color: white; padding: 4px 14px; border-radius: 999px;
  font-size: 15px; font-weight: 700; margin: 4px 0 10px; }
.r-conf { font-size: 14px; color: #6E7781; margin-left: 8px; }
.r-num { display: flex; justify-content: space-between; gap: 8px; font-size: 14px;
  border-bottom: 1px dashed #E6E8EB; padding: 5px 0; }
.r-num b { font-size: 16px; white-space: nowrap; }
.r-alert { color: #D1242F; font-weight: 700; font-size: 15px; margin-top: 10px; }
.r-why { font-size: 14px; color: #424A53; margin-top: 8px; }
.r-dec { border-radius: 12px; padding: 18px 24px; color: white; }
.r-dec .r-code { font-size: 15px; opacity: .9; letter-spacing: .08em; }
.r-dec .r-label { font-size: 36px; font-weight: 800; line-height: 1.1; }
.r-dec .r-rat { font-size: 18px; margin-top: 8px; }
.r-gain { border: 1px solid #D0D7DE; border-radius: 12px; padding: 16px 20px; height: 100%; }
.r-gain .r-big { font-size: 34px; font-weight: 800; color: #1A7F37; }
.r-gain .r-ic { font-size: 15px; color: #424A53; }
.r-calm { text-align: center; padding: 36px 12px; border: 2px dashed #8C959F;
  border-radius: 16px; font-size: 32px; font-weight: 700; color: #424A53; }
.r-red { background: #FFEBE9; border: 2px solid #D1242F; color: #82071E; border-radius: 10px;
  padding: 12px 18px; font-size: 18px; font-weight: 700; }
.r-green { background: #DAFBE1; border: 2px solid #1A7F37; color: #0F5323; border-radius: 10px;
  padding: 10px 18px; font-size: 16px; font-weight: 600; }
.r-table { width: 100%; border-collapse: collapse; font-size: 15px; }
.r-table th { text-align: right; color: #424A53; font-weight: 600; padding: 6px 8px;
  border-bottom: 2px solid #D0D7DE; }
.r-table td { text-align: right; padding: 5px 8px; border-bottom: 1px solid #E6E8EB; }
.r-table td:first-child, .r-table th:first-child { text-align: left; }
.r-table tr.r-total td { font-weight: 800; border-top: 2px solid #D0D7DE; }
.r-table td.r-bad { color: #D1242F; font-weight: 800; }
.r-foot { font-size: 14px; color: #6E7781; border-top: 1px solid #D0D7DE; padding-top: 10px;
  margin-top: 24px; }
.r-foot code { font-size: 14px; }
.r-foot a { color: #0969DA; }
</style>
"""


def esc(text: object) -> str:
    return html.escape(str(text))


def num(value: float | str, decimals: int = 0) -> str:
    if isinstance(value, str):
        return value
    return f"{value:,.{decimals}f}"


def eur(value: float | None, decimals: int = 0) -> str:
    return "n/a" if value is None else f"€{num(value, decimals)}"


def with_unit(value: float | str, unit: str) -> str:
    text = num(value, 1 if isinstance(value, float) and value % 1 else 0)
    if unit == "€":
        return f"€{text}"
    if unit == "%":
        return f"{text}%"
    return f"{text} {unit}" if unit else text


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(add_help=False)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--demo", dest="demo", action="store_true", default=None)
    mode.add_argument("--backend", dest="demo", action="store_false")
    args, _ = ap.parse_known_args(argv)
    if args.demo is None:
        args.demo = os.environ.get("RATION_UI_MODE", "demo").lower() != "backend"
    return args


@st.cache_data(show_spinner=False)
def cached_runs(demo: bool) -> LoadedRuns:
    return load_runs(demo)


# --------------------------------------------------------------------------- sections


def header(run: DemoRun, loaded: LoadedRuns) -> None:
    label = run.product_params.label if run.product_params else run.product
    if run.is_synthetic:
        tag = '<span class="r-tag" style="background:#FFF8C5;color:#7D4E00">Synthetic data</span>'
    else:
        tag = '<span class="r-tag" style="background:#DDF4FF;color:#0550AE">Merchant data</span>'
    src = "frozen demo" if loaded.source == "fixtures" else "pipeline"
    cost = "n/a" if run.run_cost_eur is None else f"€{num(run.run_cost_eur, 3)}"
    st.markdown(
        f"""<div class="r-head">
        <div><h1>RATION</h1>
        <div class="r-sub">Run of {esc(fr_date(run.run_date))}, {run_year(run)} ·
        <b>{esc(label)}</b> · {tag} <span class="r-tag" style="background:#F6F8FA;color:#424A53">
        source: {src}</span></div></div>
        <div class="r-cost">Cost of this run (agents + planner)<b>{cost}</b></div>
        </div>""",
        unsafe_allow_html=True,
    )


def run_year(run: DemoRun) -> str:
    return run.run_date[:4]


def brief_card(brief: AgentBrief | None, agent: str) -> str:
    name, role, color = AGENTS[agent]
    if brief is None:
        return (
            f'<div class="r-card" style="--c:{color}"><h3>{name}</h3>'
            f'<div class="r-role">{role}</div><div class="r-alert">Brief missing '
            "(agent failed): the planner accounts for it.</div></div>"
        )
    vlabel, vcolor = VERDICTS[brief.verdict]
    nums = "".join(
        f'<div class="r-num"><span>{esc(k.label)}</span>'
        f"<b>{esc(with_unit(k.value, k.unit))}</b></div>"
        for k in brief.key_numbers[:3]
    )
    alert = f'<div class="r-alert">⚠ {esc(brief.alert)}</div>' if brief.alert else ""
    why = f'<div class="r-why">{esc(brief.rationale)}</div>' if brief.rationale else ""
    return (
        f'<div class="r-card" style="--c:{color}"><h3>{name}</h3>'
        f'<div class="r-role">{role}</div>'
        f'<span class="r-badge" style="background:{vcolor}">{vlabel}</span>'
        f'<span class="r-conf">confidence {round(brief.confidence * 100)}%</span>'
        f"{nums}{alert}{why}</div>"
    )


def briefs_section(run: DemoRun) -> None:
    st.markdown("## The four audits")
    by_agent = {b.agent: b for b in run.briefs}
    cols = st.columns(4, gap="small")
    for col, agent in zip(cols, AGENTS, strict=True):
        col.markdown(brief_card(by_agent.get(agent), agent), unsafe_allow_html=True)
    extra = [b for b in run.briefs if b.agent not in AGENTS]
    if extra:
        with st.expander("Other opinions (non-binding)"):
            for b in extra:
                st.markdown(
                    f"**{OTHER_AGENTS.get(b.agent, b.agent)}** · {VERDICTS[b.verdict][0]} · "
                    f"{b.rationale}"
                )


def conclusion_section(run: DemoRun) -> None:
    c = run.conclusion
    st.markdown("## The recommendation")
    label, color = DECISIONS[c.decision]
    left, right = st.columns([3, 1], gap="medium")
    left.markdown(
        f'<div class="r-dec" style="background:{color}"><div class="r-code">{c.decision}</div>'
        f'<div class="r-label">{label}</div><div class="r-rat">{esc(c.rationale)}</div></div>',
        unsafe_allow_html=True,
    )
    if c.expected_gain_eur:
        g = c.expected_gain_eur
        right.markdown(
            f'<div class="r-gain"><div class="r-ic">Expected saving (P50)</div>'
            f'<div class="r-big">{eur(g.p50)}</div>'
            f'<div class="r-ic">80% interval: {eur(g.p10)} to {eur(g.p90)}</div></div>',
            unsafe_allow_html=True,
        )
    elif c.escalation_target:
        right.markdown(
            f'<div class="r-gain"><div class="r-ic">Who to contact</div>'
            f'<div style="font-size:22px;font-weight:700">{esc(c.escalation_target)}</div></div>',
            unsafe_allow_html=True,
        )
    if c.guard_notes:
        st.markdown(
            '<div class="r-red">Guards: ' + esc(" · ".join(c.guard_notes)) + "</div>",
            unsafe_allow_html=True,
        )
    if c.rejected_alternatives:
        with st.expander(f"Rejected alternatives ({len(c.rejected_alternatives)})"):
            for alt in c.rejected_alternatives:
                alt_label = DECISIONS.get(alt.option, (alt.option, ""))[0]
                st.markdown(f"**{alt_label}** ({alt.option}) : {alt.reason}")
    if run.challenge:
        stance = {"AGREE": "agrees", "CHALLENGE": "challenges", "OBJECT": "objects"}
        with st.expander(f"The contrarian {stance[run.challenge.stance]}"):
            st.markdown(run.challenge.summary)
            for o in run.challenge.objections:
                st.markdown(f"- {o}")


def plan_section(run: DemoRun, scenario: str) -> tuple[dict[int, float], PlanCheck, bool]:
    st.markdown("## The purchase plan")
    recommended = {wp.week: wp.kg for wp in run.plan()}
    params = run.product_params
    top = params.capacity_kg if params else max(recommended.values()) * 2
    slider_max = int(max(top, max(recommended.values()) * 1.5) // SLIDER_STEP + 1) * SLIDER_STEP

    def reset() -> None:
        for w, kg in recommended.items():
            st.session_state[f"{scenario}_w{w}"] = int(kg)

    weeks = sorted(recommended)
    cols = st.columns(len(weeks), gap="small")
    plan: dict[int, float] = {}
    for col, w in zip(cols, weeks, strict=True):
        plan[w] = float(
            col.slider(
                week_label(run, w),
                min_value=0,
                max_value=slider_max,
                value=int(recommended[w]),
                step=SLIDER_STEP,
                key=f"{scenario}_w{w}",
            )
        )
    modified = any(abs(plan[w] - recommended[w]) > 1e-6 for w in weeks)
    if modified:
        st.button("Back to the recommended plan", on_click=reset, key=f"{scenario}_reset")

    check = check_plan(run, plan)
    price = run.forecast("purchase_price_eur")
    rec_by_week = {wp.week: wp for wp in run.plan()}
    left, right = st.columns([3, 2], gap="medium")
    rows = []
    for w in weeks:
        wp = rec_by_week.get(w)
        up = wp.expected_price_eur if wp and wp.expected_price_eur else price[w].p50
        stock = check.projection.peak_kg[w] if w < len(check.projection.peak_kg) else 0.0
        bad = params is not None and stock > params.capacity_kg + 1e-6
        occ = f"{round(100 * stock / params.capacity_kg)}%" if params else "n/a"
        changed = " ✎" if abs(plan[w] - recommended[w]) > 1e-6 else ""
        rows.append(
            f"<tr><td>{esc(week_label(run, w))}</td><td>{num(plan[w])} kg{changed}</td>"
            f"<td>€{num(up, 2)}</td><td>{eur(plan[w] * up)}</td>"
            f'<td class="{"r-bad" if bad else ""}">{num(stock)} kg</td>'
            f'<td class="{"r-bad" if bad else ""}">{occ}</td></tr>'
        )
    rows.append(
        f'<tr class="r-total"><td>Total</td><td>{num(check.total_kg)} kg</td><td></td>'
        f"<td>{eur(check.total_cost_eur)}</td><td></td><td></td></tr>"
    )
    left.markdown(
        '<table class="r-table"><tr><th>Week</th><th>Quantity</th><th>Expected price</th>'
        "<th>Cost</th><th>Projected stock</th><th>Fill</th></tr>" + "".join(rows) + "</table>",
        unsafe_allow_html=True,
    )
    if params:
        right.plotly_chart(
            stock_chart(run, check.projection.peak_kg, weeks, params.capacity_kg),
            config={"displayModeBar": False},
            key=f"{scenario}_stock",
        )
    return plan, check, modified


def validator_banner(slot, check: PlanCheck) -> None:
    if check.passed:
        names = " · ".join(f"✓ {VALIDATOR_NAMES.get(r.name, r.name)}" for r in check.results)
        slot.markdown(
            f'<div class="r-green">All validators green: {names}</div>', unsafe_allow_html=True
        )
        return
    failed = [r for r in check.results if not r.passed]
    lines = "<br>".join(f"✗ {VALIDATOR_NAMES.get(r.name, r.name)}: {esc(r.detail)}" for r in failed)
    slot.markdown(
        f'<div class="r-red">Plan blocked: approval disabled.<br>{lines}</div>',
        unsafe_allow_html=True,
    )


def decision_section(
    run: DemoRun,
    scenario: str,
    plan: dict[int, float],
    check: PlanCheck | None,
    modified: bool,
    source: str,
) -> None:
    st.markdown("## Your decision")
    done_key = f"{scenario}_done"
    if st.session_state.get(done_key):
        row = st.session_state[done_key]
        verb = "approved" if row["status"] == "APPROVED" else "rejected"
        extra = " (modified plan)" if row["modified"] else ""
        st.success(
            f"Decision {verb}{extra} by {row['approved_by']}, saved to "
            "data/decisions.jsonl. No order was placed."
        )
        if st.button("Clear", key=f"{scenario}_undo"):
            st.session_state.pop(done_key)
            st.rerun()
        return

    who, note = st.columns([1, 2])
    approved_by = who.text_input("Approved by", value="The merchant", key=f"{scenario}_who")
    note_txt = note.text_input(
        "Note",
        value="",
        key=f"{scenario}_note",
        placeholder="Why you approve, modify or reject",
    )
    ok = check is None or check.passed
    b1, b2, b3 = st.columns(3)
    approve = b1.button(
        "Approve",
        type="primary",
        disabled=not ok or modified,
        key=f"{scenario}_approve",
        width="stretch",
    )
    approve_mod = b2.button(
        "Modify then approve",
        disabled=not ok or not modified,
        key=f"{scenario}_approve_mod",
        width="stretch",
    )
    reject = b3.button("Reject", key=f"{scenario}_reject", width="stretch")
    if not ok:
        st.caption("Approval stays disabled while a validator is red.")
    if approve or approve_mod or reject:
        try:
            row = record_decision(
                scenario=scenario,
                product=run.product,
                run_date=run.run_date,
                recommended_decision=run.conclusion.decision,
                status="REJECTED" if reject else "APPROVED",
                approved_by=approved_by.strip() or "anonymous",
                note=note_txt.strip(),
                modified=bool(approve_mod),
                plan=plan,
                validators={r.name: r.passed for r in check.results} if check else {},
                source=source,
            )
        except OSError:
            log.exception("could not write the decision")
            st.error("The decision could not be saved (data/decisions.jsonl).")
            return
        st.session_state[done_key] = row
        st.rerun()


def footer(run: DemoRun) -> None:
    traces = []
    for agent, tid in run.langfuse_trace_ids.items():
        name = AGENTS.get(agent, (OTHER_AGENTS.get(agent, agent),))[0]
        url = run.langfuse_trace_urls.get(agent)
        traces.append(
            f'<a href="{esc(url)}" target="_blank">{esc(name)}</a>'
            if url
            else f"{esc(name)} <code>{esc(tid)}</code>"
        )
    trace_txt = " · ".join(traces) if traces else "no trace for this run"
    st.markdown(
        f'<div class="r-foot">Langfuse traces: {trace_txt}<br>'
        "<b>No action without human approval.</b> RATION recommends, the merchant "
        "decides. Nothing is ordered or sent to a supplier.</div>",
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------------------ page


def render(demo: bool) -> None:
    loaded = cached_runs(demo)
    if not loaded.runs:
        st.warning("No run to display.")
        return
    keys = list(loaded.runs)
    scenario = (
        st.segmented_control(
            "Scenario",
            keys,
            default=keys[0],
            format_func=lambda k: SCENARIO_LABELS.get(k, loaded.runs[k].title or k),
            label_visibility="collapsed",
            key="scenario",
        )
        or keys[0]
    )
    run = loaded.runs[scenario]
    for n in loaded.notices:
        st.info(n)

    header(run, loaded)
    banner = st.empty()
    st.plotly_chart(fan_chart(run), config={"displayModeBar": False}, key=f"{scenario}_fan")
    briefs_section(run)

    decision = run.conclusion.decision
    if decision == "NO_ACTION":
        st.markdown("## The recommendation")
        st.markdown(
            '<div class="r-calm">The signal is calm. Buy as usual.</div>',
            unsafe_allow_html=True,
        )
        footer(run)
        return

    conclusion_section(run)
    check: PlanCheck | None = None
    plan: dict[int, float] = {}
    modified = False
    if run.plan():
        plan, check, modified = plan_section(run, scenario)
        validator_banner(banner, check)
    decision_section(run, scenario, plan, check, modified, loaded.source)
    footer(run)


def main() -> None:
    st.set_page_config(
        page_title="RATION", page_icon="🥕", layout="wide", initial_sidebar_state="collapsed"
    )
    st.markdown(CSS, unsafe_allow_html=True)
    args = parse_args(sys.argv[1:])
    try:
        render(args.demo)
    except Exception:  # noqa: BLE001 - the jury must never see a stack trace
        log.exception("UI error")
        st.error("This screen could not be displayed. Details are in the console.")


main()
