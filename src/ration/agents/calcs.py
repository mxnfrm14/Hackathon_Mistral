"""Pure calculation functions behind the agent tools (METHODOLOGY §3, §11.4, bakery rules).

Plain Python / pandas in, plain dicts out. Nothing here reads a database: the data comes from
`BakeryData` (leakage-safe) or from arguments.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from ration import bakery
from ration.agents.data import BakeryData
from ration.agents.series import Series
from ration.config import EPISODE_THRESHOLD, EPISODE_TRAILING_WEEKS
from ration.events import EVENT_WINDOWS, events_in_horizon, weekly_event_features
from ration.forecast.savings import ANNUAL_CARRYING_RATE, Plan, expected_saving

DAY = timedelta(days=1)


def _iso(d) -> str:
    return pd.Timestamp(d).date().isoformat()


def _monday(d) -> date:
    d = pd.Timestamp(d).date()
    return d - timedelta(days=d.weekday())


def price_episodes(prices: pd.DataFrame, weeks: int) -> dict:
    """Price episodes (METHODOLOGY §3) among the last `weeks` weeks of `prices`.

    Week w is an episode when price(w) / mean(price of the 4 weeks before w) - 1 > 0.08
    (strictly). Weeks without 4 trailing values are never episodes.
    """
    df = prices.sort_values("week_start").reset_index(drop=True)
    p = df["price_eur_per_kg"].astype(float)
    trailing = p.shift(1).rolling(EPISODE_TRAILING_WEEKS).mean()
    ratio = (p / trailing - 1).round(9)  # 10.8/10 - 1 must be exactly the threshold
    is_ep = (ratio > EPISODE_THRESHOLD).fillna(False)
    recent = is_ep.iloc[-weeks:] if weeks > 0 else is_ep.iloc[0:0]
    ep_weeks = [_iso(w) for w in df.loc[recent[recent].index, "week_start"]]
    return {
        "n_episodes": len(ep_weeks),
        "episode_weeks": ep_weeks,
        "latest_week_in_episode": bool(len(is_ep) and is_ep.iloc[-1]),
        "threshold": EPISODE_THRESHOLD,
        "trailing_weeks": EPISODE_TRAILING_WEEKS,
    }


def simple_carrying_cost(kg: float, price_eur_per_kg: float, weeks_held: int) -> dict:
    return {
        "carrying_cost_eur": ANNUAL_CARRYING_RATE * kg * price_eur_per_kg * weeks_held / 52,
        "annual_rate": ANNUAL_CARRYING_RATE,
    }


def saving_at_quantiles(
    plan: Plan, forecasts: pd.DataFrame, spot_prices: list[float] | np.ndarray | pd.Series
) -> dict:
    """Thin wrapper over `expected_saving` (round 2; not a round-1 tool)."""
    p10, p50, p90 = expected_saving(plan, forecasts, spot_prices)
    return {"saving_p10_eur": p10, "saving_p50_eur": p50, "saving_p90_eur": p90}


def days_of_cover(stock_kg: float, weekly_need_kg: list[float], shelf_life_days: int) -> dict:
    """Days the stock lasts at the mean daily need of the last 4 known weeks."""
    known = [float(v) for v in weekly_need_kg if v is not None and not pd.isna(v)][-4:]
    daily = float(np.mean(known)) / 7 if known else 0.0
    out = {"shelf_life_days": shelf_life_days}
    if daily <= 0:
        return {
            "days_of_cover": None,
            **out,
            "cover_exceeds_shelf_life": False,
            "excess_kg_at_risk": 0.0,
            "note": "no known need over the last 4 weeks: cover cannot be computed",
        }
    cover = stock_kg / daily
    return {
        "days_of_cover": cover,
        **out,
        "cover_exceeds_shelf_life": cover > shelf_life_days,
        "excess_kg_at_risk": max(0.0, stock_kg - daily * shelf_life_days),
    }


def bake_hours_vs_roster(weekly_hours: Series, as_of, weeks_ahead: int = 8) -> dict:
    """Roster capacity (FICTIONAL) vs the bake hours needed, for the upcoming weeks.

    Available hours = sum of bakers' weekly hours minus bakers on leave that week. The reference
    is the needed hours of the same calendar week last year (52 weeks earlier); gap = reference -
    available (positive = shortage).
    """
    known = {w: v for w, v in zip(weekly_hours.weeks, weekly_hours.values, strict=True)}
    last52 = [v for w, v in sorted(known.items()) if v is not None][-52:]
    p90 = float(np.percentile(last52, 90)) if last52 else None
    bakers = bakery.STAFF_ROSTER["bakers"]
    first = _monday(as_of)
    rows = []
    for i in range(weeks_ahead):
        monday = first + timedelta(weeks=i)
        on_leave = [b["name"] for b in bakers if _iso(monday) in b["leave_weeks"]]
        available = sum(b["weekly_hours"] for b in bakers if b["name"] not in on_leave)
        ref = known.get(monday - timedelta(weeks=52))
        rows.append(
            {
                "week_start": _iso(monday),
                "available_hours": float(available),
                "bakers_on_leave": on_leave,
                "reference_hours_last_year": ref,
                "gap_hours": None if ref is None else float(ref - available),
            }
        )
    return {
        "weeks": rows,
        "p90_needed_hours_last_52_weeks": p90,
        "max_overtime_hours_per_baker_week": bakery.STAFF_ROSTER[
            "max_overtime_hours_per_baker_week"
        ],
        "is_fictional_roster": True,
    }


def event_uplift(data: BakeryData, event: str, articles: tuple[str, ...]) -> dict:
    """Units in the event weeks / mean units of the 4 weeks right before, per fully known year."""
    if event not in EVENT_WINDOWS:
        raise ValueError(f"unknown event {event!r}; valid: {sorted(EVENT_WINDOWS)}")
    wk = data.weekly_units(articles)
    if wk.empty:
        return {"event": event, "years": [], "mean_uplift": None}
    wk = wk.assign(week_start=pd.to_datetime(wk["week_start"]).dt.date).set_index("week_start")
    units, sim = wk["units"], wk["simulated_share"]
    first_known = wk.index.min()
    years, skipped = [], []
    for year in range(first_known.year, data.as_of.year + 1):
        start, end = EVENT_WINDOWS[event](year)
        ev_weeks, w = [], _monday(start)
        while w <= end:
            ev_weeks.append(w)
            w += timedelta(weeks=1)
        missing = [w for w in ev_weeks if w not in units.index or pd.isna(units[w])]
        if missing:
            skipped.append({"year": year, "reason": "event weeks not all known at as_of"})
            continue
        # Baseline: step back from the first event week, skipping weeks that touch ANY event.
        base_weeks, w, reason = [], ev_weeks[0], None
        while len(base_weeks) < 4:
            w -= timedelta(weeks=1)
            if w < first_known:
                reason = "fewer than 4 clean (non-event) known weeks before the event"
                break
            if w in units.index and pd.isna(units[w]):
                reason = f"baseline week {w.isoformat()} missing"
                break
            if w not in units.index:
                reason = f"baseline week {w.isoformat()} missing"
                break
            if not weekly_event_features([w])[list(EVENT_WINDOWS)].iloc[0].any():
                base_weeks.append(w)
        if reason:
            skipped.append({"year": year, "reason": reason})
            continue
        base = float(np.mean([units[w] for w in base_weeks]))
        if base <= 0:
            skipped.append({"year": year, "reason": "baseline units are zero"})
            continue
        ev_units = float(sum(units[w] for w in ev_weeks))
        sim_units = sum(units[w] * (sim[w] if pd.notna(sim[w]) else 0.0) for w in ev_weeks)
        years.append(
            {
                "year": year,
                "uplift": float(np.mean([units[w] for w in ev_weeks])) / base,
                "simulated_share": float(sim_units / ev_units) if ev_units > 0 else None,
            }
        )
    mean = float(np.mean([y["uplift"] for y in years])) if years else None
    out = {"event": event, "years": years, "mean_uplift": mean}
    if skipped:
        out["skipped_years"] = skipped
        out["note"] = "some years were skipped: " + "; ".join(
            f"{k['year']}: {k['reason']}" for k in skipped
        )
    return out


def upcoming_events(as_of, horizon_weeks: int = 8) -> list[dict]:
    today = pd.Timestamp(as_of).date()
    return [
        {
            "event": e["event"],
            "start": _iso(e["start"]),
            "end": _iso(e["end"]),
            "weeks_from_now": max(0, (e["start"] - today).days // 7),
        }
        for e in events_in_horizon(today, horizon_weeks)
    ]
