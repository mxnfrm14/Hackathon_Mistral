"""Shared fixtures: one synthetic market, reused by every test module.

Generating the market takes about 40 ms, so it is cached at session scope and
treated as read-only by the tests. Anything that needs to mutate a frame copies
it first.
"""

from __future__ import annotations

import json
import re
import threading

import pandas as pd
import pytest

from ration.backtest.truth import TruthStore
from ration.synth.generate_market import GeneratorParams, generate_market


@pytest.fixture(scope="session")
def params() -> GeneratorParams:
    return GeneratorParams()


@pytest.fixture(scope="session")
def market(params: GeneratorParams) -> pd.DataFrame:
    return generate_market(params)


@pytest.fixture
def store(market: pd.DataFrame) -> TruthStore:
    # A fresh store per test: the cursor and the served watermark are mutable.
    return TruthStore(market.copy())


class ScriptedLLM:
    """Fake LLM, safe to share between threads.

    `script` is either a flat list of replies (single-agent tests) or a dict mapping an agent
    name to its list of replies; the agent is found in the system prompt ("You are the <name>
    agent"). A reply is a list of (tool, args) calls, a dict (final JSON answer) or a raw string.
    """

    model = "scripted"

    def __init__(self, script: list | dict[str, list], model: str | None = None):
        self.script = (
            {k: list(v) for k, v in script.items()} if isinstance(script, dict) else list(script)
        )
        if model:
            self.model = model
        self.calls: list[list[dict]] = []
        self._lock = threading.Lock()

    def _key(self, messages):
        system = messages[0]["content"]
        for name in self.script:
            if f"You are the {name} agent" in system:
                return name
        raise AssertionError("unknown agent in system prompt")

    def complete(self, messages, tools=None, json_mode=False):
        from ration.agents.llm_client import LLMReply, ToolCallRequest

        with self._lock:
            self.calls.append(messages)
            if isinstance(self.script, dict):
                key = self._key(messages)
                step = self.script[key].pop(0)
            else:
                key = "call"
                step = self.script.pop(0)
        usage = {"input": 10, "output": 5, "total": 15}
        if isinstance(step, list):
            return LLMReply(
                content="",
                usage=usage,
                tool_calls=[
                    ToolCallRequest(id=f"{key}-{i}", name=t, arguments=a)
                    for i, (t, a) in enumerate(step)
                ],
            )
        content = step if isinstance(step, str) else json.dumps(step)
        return LLMReply(content=content, usage=usage)


@pytest.fixture
def scripted_llm():
    """Factory: scripted_llm([...replies]) -> ScriptedLLM."""
    return ScriptedLLM


# --- Fake bakery tables (offline stand-in for ClickHouse) ---------------------------------


def _hx(text: str) -> str:
    """Hex of latin-1 bytes, as some real text columns are stored."""
    return text.encode("latin-1").hex()


FAKE_AS_OF = pd.Timestamp("2026-03-11 06:00", tz="UTC")  # a Wednesday


def build_fake_tables(as_of: pd.Timestamp = FAKE_AS_OF) -> dict[str, pd.DataFrame]:
    """Raw frames shaped like the live tables. Rows after `as_of` carry huge values on purpose."""
    cutoff = as_of.tz_localize(None)
    rows = []
    # Closed week and fully empty week (gap) to test NaN handling.
    closed_week = pd.date_range("2025-08-04", "2025-08-10")
    gap_week = pd.date_range("2025-09-01", "2025-09-07")
    for d in pd.date_range("2024-01-01", "2026-06-30"):
        issued = d + pd.Timedelta(days=1)  # known at the end of the day (UTC midnight)
        future = issued > cutoff
        if d in gap_week:
            continue
        if d in closed_week:
            rows.append((d, "__CLOSED__", 0, 0, "real", "", issued))
            continue
        origin = "simulated" if d >= pd.Timestamp("2025-01-01") else "real"
        mult = 1_000_000 if future else 1
        rows.append((d, "CROISSANT", 100 * mult, 1, origin, "", issued))
        rows.append((d, "TRADITIONAL BAGUETTE", 200 * mult, 1, origin, "", issued))
        if d.month == 1 and d.day <= 20 or d.month == 12 and d.day >= 20:
            rows.append((d, "GALETTE 8 PERS", 30 * mult, 1, origin, "galette_des_rois", issued))
    # Future galette rows (huge values): leakage tests on event series must see them if read.
    for d in pd.date_range(cutoff.normalize() + pd.Timedelta(days=1), "2026-04-30"):
        rows.append(
            (
                d,
                "GALETTE 8 PERS",
                30_000_000,
                1,
                "simulated",
                "galette_des_rois",
                d + pd.Timedelta(days=1),
            )
        )
    sales = pd.DataFrame(
        rows, columns=["sale_date", "article", "units", "is_open", "origin", "event", "issued_at"]
    )

    months = pd.date_range("2024-01-26", "2026-12-26", freq="MS") + pd.Timedelta(days=25)
    big = lambda d: 999.0 if d + pd.Timedelta(days=7) > cutoff else None  # noqa: E731
    butter = []
    for d in months:
        v = big(d) or 5.0
        butter.append(
            (
                d,
                "Grossistes",
                "MIN de Rungis : beurre, fromage (mensuel)",
                _hx("BEURRE pasteurisé"),
                str(v),
            )
        )
        butter.append(
            (
                d,
                "Grossistes",
                "MIN de Rungis : beurre, fromage (mensuel)",
                _hx("BEURRE pasteurisé plaquette 250g"),
                str(big(d) or 5.5),
            )
        )
    for d, v in ((pd.Timestamp("2026-03-03"), "7.0"), (pd.Timestamp("2026-03-08"), "8.0")):
        butter.append(
            (
                d,
                "Grossistes",
                "MIN de Rungis : beurre, fromage (mensuel)",
                _hx("BEURRE pasteurisé"),
                v,
            )
        )
    butter = pd.DataFrame(butter, columns=["date", "seller", "market", "unit", "pricing"])

    eggs = []
    for d in pd.date_range("2024-01-01", "2026-12-28", freq="W-MON"):
        v = 99999.0 if d + pd.Timedelta(days=7) > cutoff else 15.0
        eggs.append(
            (
                d,
                "Oeuf",
                "Grossistes",
                "MIN de Rungis : Suf",
                _hx("euro HT les 100 pièces"),
                str(v).replace(".", ","),
            )
        )
        eggs.append(
            (
                d,
                "Oeuf",
                _hx("Détaillant"),
                "Lait Oeuf DETAIL GMS",
                _hx("euro TTC la boîte de 6"),
                "2.5",
            )
        )
    eggs = pd.DataFrame(eggs, columns=["date", "product", "seller", "market", "unir", "pricing"])

    milk = []
    for d in pd.date_range("2024-01-01", "2026-12-28", freq="W-MON"):
        v = 99.0 if d + pd.Timedelta(days=7) > cutoff else 1.0
        milk.append((d, _hx("LAIT UHT demi écrémé brique"), "euro TTC le litre", str(v)))
        milk.append((d, _hx("LAIT UHT biologique demi écrémé brique"), "euro TTC le litre", "1.4"))
    milk = pd.DataFrame(milk, columns=["date", "name", "unit", "pricing"])

    sugar = [("date", "average_eur_per_ton")]
    for m in pd.period_range("2024-01", "2026-12", freq="M"):
        month_end = m.to_timestamp(how="end").normalize()
        sugar.append((str(m), "99999" if month_end + pd.Timedelta(days=7) > cutoff else "500"))
    sugar = pd.DataFrame(sugar, columns=["c1", "c2"])

    flour = pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", "2025-01-01", freq="MS"),
            "flour_price_index": "125.3",
        }
    )
    stock = pd.DataFrame(columns=["ingredient", "kg", "issued_at", "is_fictional", "source"])
    return {
        "sales_app_daily": sales,
        "butter_pricing": butter,
        "egg_pricing": eggs,
        "milk_pricing": milk,
        "sugar_pricing": sugar,
        "flour_indice": flour,
        "stock_levels": stock,
    }


def make_fake_query(tables: dict[str, pd.DataFrame]):
    """Serve ALL rows of the table named in the SQL: filtering is BakeryData's job."""

    def query(sql: str, parameters: dict | None = None) -> pd.DataFrame:
        table = re.search(r"\bFROM\s+(\w+)", sql).group(1)
        df = tables[table].copy()
        if "max(sale_date)" in sql:
            return pd.DataFrame({"d": [df["sale_date"].max()]})
        return df

    return query


@pytest.fixture
def as_of() -> pd.Timestamp:
    return FAKE_AS_OF


@pytest.fixture
def fake_tables() -> dict[str, pd.DataFrame]:
    return build_fake_tables()


@pytest.fixture
def fake_query(fake_tables):
    return make_fake_query(fake_tables)


@pytest.fixture
def fake_bakery_data(as_of, fake_query):
    from ration.agents.data import BakeryData

    return BakeryData(as_of, query=fake_query)
