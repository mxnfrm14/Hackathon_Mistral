"""Data contract between the data workstream and the agents.

A teammate builds the real provider (Kaggle bakery sales, Rungis/Metro prices, fictional
initial stock). Anything that implements `DataProvider` can feed the agents; see
docs/AGENTS_DATA_CONTRACT.md for the full contract.

Anti-leakage: agents never touch a provider directly. `VisibleData` wraps it for ONE
decision instant `as_of` and only serves rows with `issued_at <= as_of`. Snapshots (stock,
finance, staff) dated after `as_of` raise `LeakageError` instead of being silently used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

import pandas as pd

from ration.forecast.base import as_utc

SeriesKind = Literal["sales", "usage", "price"]
SERIES_KINDS: tuple[str, ...] = ("sales", "usage", "price")

# Required columns of each history frame. `item` is a product (sales) or an ingredient.
HISTORY_COLUMNS: dict[str, tuple[str, ...]] = {
    "sales": ("product", "week_start", "issued_at", "units"),
    "usage": ("ingredient", "week_start", "issued_at", "quantity"),
    "price": ("ingredient", "week_start", "issued_at", "price_eur"),
}
_ITEM_COL = {"sales": "product", "usage": "ingredient", "price": "ingredient"}
_VALUE_COL = {"sales": "units", "usage": "quantity", "price": "price_eur"}


class LeakageError(RuntimeError):
    """A provider served data published after the decision instant."""


@dataclass(frozen=True)
class Product:
    """A finished good sold by the bakery."""

    name: str
    label: str
    production_minutes_per_unit: float  # bakers' time to make one unit


@dataclass(frozen=True)
class Ingredient:
    name: str
    label: str
    unit: Literal["kg", "l", "unit"]
    shelf_life_days: int
    storage_zone: Literal["dry", "cold", "frozen"]
    kg_per_unit: float = 1.0  # converts `unit` to kg for storage capacity (eggs: ~0.06)
    suppliers: tuple[str, ...] = ()


@dataclass(frozen=True)
class StockLevel:
    ingredient: str
    quantity: float  # in the ingredient's unit
    issued_at: pd.Timestamp  # when the count was taken (UTC)
    oldest_lot_age_days: int | None = None
    is_fictional: bool = True  # initial stock is invented (CLAUDE.md): say so


@dataclass(frozen=True)
class Snapshot:
    """A dated dict (finance, staff, storage capacity)."""

    issued_at: pd.Timestamp
    values: dict = field(default_factory=dict)
    provenance: str = "SYNTHETIC"


class DataProvider(Protocol):
    """What the agents need. History frames follow `HISTORY_COLUMNS`, one row per week.

    `issued_at` is the UTC instant the row became known (for weekly sales: the end of
    the week at the earliest, never its Monday).
    """

    def provenance(self) -> dict[str, str]:
        """Dataset name -> where it comes from, e.g. {"sales": "real: Kaggle ...",
        "stock": "FICTIONAL"}. Shown to every agent and in the output."""
        ...

    def products(self) -> list[Product]: ...
    def ingredients(self) -> list[Ingredient]: ...
    def sales_history(self) -> pd.DataFrame: ...
    def usage_history(self) -> pd.DataFrame: ...
    def price_history(self) -> pd.DataFrame: ...
    def stock(self, as_of: pd.Timestamp) -> list[StockLevel]: ...

    def storage_capacity(self, as_of: pd.Timestamp) -> Snapshot:
        """values: {zone: capacity_kg} for "dry", "cold", "frozen"."""
        ...

    def finance(self, as_of: pd.Timestamp) -> Snapshot:
        """values: cash_available_eur, weekly_purchase_budget_eur,
        carrying_cost_pct_per_week."""
        ...

    def staff(self, as_of: pd.Timestamp) -> Snapshot:
        """values: weekly_production_hours (normal capacity of the bakehouse team),
        absence_hours {week_start iso: hours}, extra_hourly_cost_eur,
        hiring_lead_time_weeks."""
        ...


def _check_columns(kind: str, frame: pd.DataFrame) -> None:
    missing = [c for c in HISTORY_COLUMNS[kind] if c not in frame.columns]
    if missing:
        raise ValueError(f"{kind} history is missing columns {missing}")
    if frame["issued_at"].dt.tz is None:
        raise ValueError(f"{kind} history: issued_at must be timezone-aware UTC")


class VisibleData:
    """The provider as seen at one decision instant. The only door the agents use."""

    def __init__(self, provider: DataProvider, as_of: pd.Timestamp | object):
        self.provider = provider
        self.as_of = as_utc(as_of)
        self.watermark: pd.Timestamp | None = None  # newest issued_at served, for tests
        self._history: dict[str, pd.DataFrame] = {}
        self.products = {p.name: p for p in provider.products()}
        self.ingredients = {i.name: i for i in provider.ingredients()}
        self.provenance = dict(provider.provenance())

    # -- anti-leakage core ---------------------------------------------------------------
    def _served(self, stamp: pd.Timestamp, what: str) -> None:
        stamp = as_utc(stamp)
        if stamp > self.as_of:
            raise LeakageError(
                f"{what} issued at {stamp.isoformat()} is after the decision instant "
                f"{self.as_of.isoformat()}"
            )
        if self.watermark is None or stamp > self.watermark:
            self.watermark = stamp

    def history(self, kind: str) -> pd.DataFrame:
        """Visible rows as columns (item, week_start, issued_at, value), sorted."""
        if kind not in SERIES_KINDS:
            raise ValueError(f"unknown series kind {kind!r}, expected one of {SERIES_KINDS}")
        if kind not in self._history:
            raw = {
                "sales": self.provider.sales_history,
                "usage": self.provider.usage_history,
                "price": self.provider.price_history,
            }[kind]()
            _check_columns(kind, raw)
            rows = raw.loc[raw["issued_at"] <= self.as_of]
            frame = pd.DataFrame(
                {
                    "item": rows[_ITEM_COL[kind]].to_numpy(),
                    "week_start": pd.to_datetime(rows["week_start"]).dt.date.to_numpy(),
                    "issued_at": rows["issued_at"].to_numpy(),
                    "value": rows[_VALUE_COL[kind]].to_numpy(dtype=float),
                }
            )
            if "source" in rows.columns:
                frame["source"] = rows["source"].to_numpy()
            frame = frame.sort_values(["item", "week_start"], ignore_index=True)
            if not frame.empty:
                self._served(pd.Timestamp(frame["issued_at"].max()), f"{kind} history")
            self._history[kind] = frame
        return self._history[kind]

    def series(self, kind: str, item: str) -> pd.DataFrame:
        frame = self.history(kind)
        return frame.loc[frame["item"] == item].reset_index(drop=True)

    def stock(self) -> list[StockLevel]:
        levels = self.provider.stock(self.as_of)
        for level in levels:
            self._served(level.issued_at, f"stock of {level.ingredient}")
        return levels

    def _snapshot(self, name: str) -> Snapshot:
        snap = getattr(self.provider, name)(self.as_of)
        self._served(snap.issued_at, name)
        return snap

    def storage_capacity(self) -> Snapshot:
        return self._snapshot("storage_capacity")

    def finance(self) -> Snapshot:
        return self._snapshot("finance")

    def staff(self) -> Snapshot:
        return self._snapshot("staff")

    def items(self, kind: str) -> list[str]:
        return list(self.products) if kind == "sales" else list(self.ingredients)

    def non_real_datasets(self) -> list[str]:
        """Datasets that are synthetic or fictional, to be labelled as such everywhere."""
        return [k for k, v in self.provenance.items() if not v.lower().startswith("real")]
