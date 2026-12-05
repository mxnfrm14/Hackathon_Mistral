"""Build ``fixtures/demo_week.json``: the three frozen runs of the jury demo.

``uv run python -m ration.ui.build_fixtures``

All numbers are SYNTHETIC, hand-shaped for the story (spec §13), and labelled as
such in the file and on screen. They follow the ``DemoRun`` contract exactly, so the
real pipeline can replace them without touching the display code.

- ``fete``: poultry before Christmas, price peak in week 3, STAGGER. The recommended
  plan is valid, but week 3 fills the cold room exactly: one slider
  notch up (+10 kg) trips ``storage_cap`` live.
- ``refus``: strawberries, 4-day shelf life, Quality BLOCKED, ESCALATE.
- ``silence``: flour, four CALM briefs, NO_ACTION.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

from .contract import DemoRun

RUN_DATE = date(2026, 12, 1)
WEEK0 = RUN_DATE - timedelta(days=RUN_DATE.weekday())  # Monday of the run's week
ISSUED_AT = f"{WEEK0.isoformat()}T06:00:00Z"
FIXTURE_PATH = Path(__file__).parent / "fixtures" / "demo_week.json"
FETES = [{"label": "Holidays", "start": "2026-12-21", "end": "2027-01-03"}]


def _band(p50: list[float], base_spread: float, decimals: int) -> list[tuple]:
    out = []
    for h, v in enumerate(p50):
        spread = base_spread + 0.012 * h
        out.append((round(v * (1 - spread), decimals), v, round(v * (1 + spread), decimals)))
    return out


def _forecasts(product: str, price: list[float], demand: list[float], spread: float) -> list:
    rows = []
    for variable, p50, dec in (
        ("purchase_price_eur", price, 2),
        ("demand_kg", demand, 0),
    ):
        for h, (lo, mid, hi) in enumerate(_band(p50, spread, dec)):
            rows.append(
                {
                    "product": product,
                    "variable": variable,
                    "target_week": (WEEK0 + timedelta(weeks=h)).isoformat(),
                    "p10": lo,
                    "p50": mid,
                    "p90": hi,
                    "issued_at": ISSUED_AT,
                }
            )
    return rows


def _kn(label: str, value, unit: str, source: str) -> dict:
    return {"label": label, "value": value, "unit": unit, "source": source}


def _traces(prefix: str, agents: list[str]) -> dict[str, str]:
    return {a: f"fixture-{prefix}-{a}" for a in agents}


def _gain(price: list[float], demand: list[float], plan: list[tuple[int, float]]) -> dict:
    """Saving of the plan vs buying each week's P50 demand at that week's P50 price."""
    weeks = range(len(plan))
    baseline = sum(demand[w] * price[w] for w in weeks)
    planned = sum(kg * price[w] for w, kg in plan)
    extra_kg = sum(kg for _, kg in plan) - sum(demand[w] for w in weeks)
    p50 = baseline - planned + extra_kg * price[len(plan)]  # leftover valued at next price
    return {"p10": round(p50 * 0.45), "p50": round(p50), "p90": round(p50 * 1.55)}


def fete() -> dict:
    price = [6.60, 6.75, 7.10, 9.10, 8.30, 6.90, 6.60, 6.50, 6.50, 6.55, 6.60, 6.65]
    demand = [125, 135, 170, 330, 250, 110, 100, 100, 105, 110, 115, 115]
    plan = [(0, 120), (1, 150), (2, 250), (3, 220), (4, 230), (5, 110), (6, 100), (7, 100)]
    gain = _gain(price, demand, plan)
    agents = ["yield", "quality", "storage", "market", "contrarian", "planner"]
    return {
        "scenario": "fete",
        "title": "Holiday peak",
        "run_date": RUN_DATE.isoformat(),
        "product": "poultry",
        "is_synthetic": True,
        "product_params": {
            "product": "poultry",
            "label": "Poultry",
            "shelf_life_days": 10,
            "capacity_kg": 350,
            "initial_stock_kg": 40,
            "initial_stock_days_left": 4,
            "budget_cap_eur": 12000,
            "channel": "rungis",
        },
        "forecasts": _forecasts("poultry", price, demand, 0.06),
        "events": FETES,
        "briefs": [
            {
                "agent": "yield",
                "product": "poultry",
                "verdict": "BUY_FAVORABLE",
                "confidence": 0.78,
                "key_numbers": [
                    _kn("P50 price rise in W3", 38, "%", "price_forecast"),
                    _kn("Expected saving (P50)", gain["p50"], "€", "yield_calc"),
                    _kn("Cost of waiting to W3, per kg", 2.0, "€", "yield_calc"),
                ],
                "alert": None,
                "rationale": "Buying in W2 instead of W3 avoids the most expensive week.",
            },
            {
                "agent": "quality",
                "product": "poultry",
                "verdict": "BUY_RISKY",
                "confidence": 0.70,
                "key_numbers": [
                    _kn("Shelf life", 10, "d", "product_params"),
                    _kn("Historical waste", 5, "%", "waste_history"),
                    _kn("Last sale day for a W2 purchase", "Dec 24", "", "shelf_life_calc"),
                ],
                "alert": "What is bought on Dec 14 must be sold by Dec 24.",
                "rationale": "Buying one week ahead is possible, not more.",
            },
            {
                "agent": "storage",
                "product": "poultry",
                "verdict": "BUY_RISKY",
                "confidence": 0.74,
                "key_numbers": [
                    _kn("Cold room capacity", 350, "kg", "stock_state"),
                    _kn("Projected peak stock (plan)", 350, "kg", "stock_projection"),
                    _kn("Current stock", 40, "kg", "stock_state"),
                ],
                "alert": "W3: cold room full (100%) with the recommended plan.",
                "rationale": "The plan fits with no margin: +10 kg in W3 overflows.",
            },
            {
                "agent": "market",
                "product": "poultry",
                "verdict": "BUY_FAVORABLE",
                "confidence": 0.66,
                "key_numbers": [
                    _kn("Christmas peak seen", "3 years / 3", "", "price_history"),
                    _kn("P90-P10 width in W3", 21, "%", "price_forecast"),
                    _kn("Forecast error over 12 wks", 7.5, "%", "forecast_eval"),
                ],
                "alert": None,
                "rationale": "The peak recurs every year and uncertainty stays contained.",
            },
        ],
        "conclusion": {
            "decision": "STAGGER",
            "rationale": (
                "Stagger: bring 80 kg forward to W2, before the Christmas peak, within the "
                "10-day shelf life and the cold room."
            ),
            "expected_gain_eur": gain,
            "rejected_alternatives": [
                {
                    "option": "BUY_NOW",
                    "reason": "Buying it all now: the poultry would expire before Christmas.",
                },
                {
                    "option": "NO_ACTION",
                    "reason": "Waiting means paying 38% more in Christmas week.",
                },
                {
                    "option": "ESCALATE",
                    "reason": "No hard block: the usual supplier is enough.",
                },
            ],
            "orders": [
                {
                    "product": "poultry",
                    "channel": "rungis",
                    "weeks_plan": [
                        {"week": w, "kg": kg, "expected_price_eur": price[w]} for w, kg in plan
                    ],
                }
            ],
            "guard_notes": [],
            "status": "PENDING_HUMAN",
        },
        "challenge": {
            "stance": "CHALLENGE",
            "summary": "The contrarian challenged the W2 lead; the plan was revised.",
            "objections": [
                "Bringing 130 kg forward to W2 left 30 kg to expire on Dec 24. Cut to +80 kg.",
            ],
        },
        "run_cost_eur": 0.047,
        "langfuse_trace_ids": _traces("fete", agents),
    }


def refus() -> dict:
    price = [5.20, 5.60, 6.40, 8.90, 7.60, 5.80, 5.40, 5.30, 5.30, 5.40, 5.50, 5.60]
    demand = [55, 60, 75, 140, 95, 50, 45, 45, 50, 50, 55, 55]
    agents = ["yield", "quality", "storage", "market", "contrarian", "planner"]
    return {
        "scenario": "refus",
        "title": "The refusal",
        "run_date": RUN_DATE.isoformat(),
        "product": "strawberries",
        "is_synthetic": True,
        "product_params": {
            "product": "strawberries",
            "label": "Strawberries",
            "shelf_life_days": 4,
            "capacity_kg": 120,
            "initial_stock_kg": 12,
            "initial_stock_days_left": 2,
            "channel": "rungis",
        },
        "forecasts": _forecasts("strawberries", price, demand, 0.10),
        "events": FETES,
        "briefs": [
            {
                "agent": "yield",
                "product": "strawberries",
                "verdict": "BUY_FAVORABLE",
                "confidence": 0.72,
                "key_numbers": [
                    _kn("P50 price rise in W3", 71, "%", "price_forecast"),
                    _kn("Extra cost if we wait (P50)", 490, "€", "yield_calc"),
                ],
                "alert": None,
                "rationale": "On price alone, buying before the peak would pay off.",
            },
            {
                "agent": "quality",
                "product": "strawberries",
                "verdict": "BLOCKED",
                "confidence": 0.95,
                "key_numbers": [
                    _kn("Shelf life", 4, "d", "product_params"),
                    _kn("Historical waste", 15, "%", "waste_history"),
                    _kn("Max possible lead", 0, "wk", "shelf_life_calc"),
                ],
                "alert": "4-day shelf life: any early purchase is lost.",
                "rationale": "No purchase can move one week earlier without expiring.",
            },
            {
                "agent": "storage",
                "product": "strawberries",
                "verdict": "CALM",
                "confidence": 0.80,
                "key_numbers": [
                    _kn("Capacity", 120, "kg", "stock_state"),
                    _kn("Current occupancy", 10, "%", "stock_state"),
                ],
                "alert": None,
                "rationale": "Space is not the issue.",
            },
            {
                "agent": "market",
                "product": "strawberries",
                "verdict": "BUY_RISKY",
                "confidence": 0.58,
                "key_numbers": [
                    _kn("P90-P10 width in W3", 34, "%", "price_forecast"),
                    _kn("Christmas peak seen", "2 years / 3", "", "price_history"),
                ],
                "alert": None,
                "rationale": "The peak is likely but uncertainty is wide.",
            },
        ],
        "conclusion": {
            "decision": "ESCALATE",
            "rationale": (
                "Price will rise 71% but strawberries keep 4 days: buying early is "
                "impossible. Negotiate a fixed price instead."
            ),
            "escalation_target": "Rungis, local grower: fixed-price contract for W3 and W4",
            "expected_gain_eur": None,
            "rejected_alternatives": [
                {
                    "option": "BUY_NOW",
                    "reason": "Blocked by Quality: everything would expire in 4 days.",
                },
                {
                    "option": "STAGGER",
                    "reason": "Even one week ahead exceeds the shelf life.",
                },
                {
                    "option": "NO_ACTION",
                    "reason": "Taking +71% in W3 without trying anything costs about €490.",
                },
            ],
            "orders": [],
            "guard_notes": [],
            "status": "PENDING_HUMAN",
        },
        "challenge": {
            "stance": "AGREE",
            "summary": "The contrarian found no better option than escalating.",
            "objections": [],
        },
        "run_cost_eur": 0.039,
        "langfuse_trace_ids": _traces("refus", agents),
    }


def silence() -> dict:
    price = [1.21, 1.20, 1.22, 1.22, 1.21, 1.21, 1.20, 1.21, 1.22, 1.22, 1.21, 1.21]
    demand = [100, 102, 104, 108, 103, 98, 99, 100, 101, 100, 99, 100]
    agents = ["yield", "quality", "storage", "market", "planner"]

    def calm(agent: str, numbers: list[dict], why: str, conf: float) -> dict:
        return {
            "agent": agent,
            "product": "flour",
            "verdict": "CALM",
            "confidence": conf,
            "key_numbers": numbers,
            "alert": None,
            "rationale": why,
        }

    return {
        "scenario": "silence",
        "title": "The silence",
        "run_date": RUN_DATE.isoformat(),
        "product": "flour",
        "is_synthetic": True,
        "product_params": {
            "product": "flour",
            "label": "Flour",
            "shelf_life_days": 180,
            "capacity_kg": 1000,
            "initial_stock_kg": 220,
            "initial_stock_days_left": 150,
            "channel": "metro",
        },
        "forecasts": _forecasts("flour", price, demand, 0.03),
        "events": FETES,
        "briefs": [
            calm(
                "yield",
                [_kn("P50 price change over 8 wks", 0.8, "%", "price_forecast")],
                "Nothing to gain from buying early.",
                0.85,
            ),
            calm(
                "quality",
                [_kn("Shelf life", 180, "d", "product_params")],
                "No expiry risk.",
                0.9,
            ),
            calm(
                "storage",
                [_kn("Current occupancy", 22, "%", "stock_state")],
                "Stock and capacity normal.",
                0.88,
            ),
            calm(
                "market",
                [_kn("P90-P10 width in W3", 7, "%", "price_forecast")],
                "No market signal.",
                0.8,
            ),
        ],
        "conclusion": {
            "decision": "NO_ACTION",
            "rationale": "The signal is calm. Buy as usual.",
            "rejected_alternatives": [],
            "orders": [],
            "guard_notes": [],
            "status": "PENDING_HUMAN",
        },
        "challenge": None,
        "run_cost_eur": 0.021,
        "langfuse_trace_ids": _traces("silence", agents),
    }


def build() -> dict:
    scenarios = {s["scenario"]: s for s in (fete(), refus(), silence())}
    for s in scenarios.values():
        DemoRun.model_validate(s)  # the fixture must honour the contract
    return {
        "_comment": "SYNTHETIC demo data, generated by ration.ui.build_fixtures. Do not edit.",
        "is_synthetic": True,
        "run_date": RUN_DATE.isoformat(),
        "scenarios": scenarios,
    }


def set_run_date(run_date: date) -> None:
    """Move the frozen runs to another date. The holiday band keeps its real dates."""
    global RUN_DATE, WEEK0, ISSUED_AT
    RUN_DATE = run_date
    WEEK0 = run_date - timedelta(days=run_date.weekday())
    ISSUED_AT = f"{WEEK0.isoformat()}T06:00:00Z"


def main() -> None:
    ap = argparse.ArgumentParser(description="Write the demo fixtures (synthetic data).")
    ap.add_argument("--run-date", default=RUN_DATE.isoformat(), help="YYYY-MM-DD")
    set_run_date(date.fromisoformat(ap.parse_args().run_date))
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {FIXTURE_PATH}")


if __name__ == "__main__":
    main()
