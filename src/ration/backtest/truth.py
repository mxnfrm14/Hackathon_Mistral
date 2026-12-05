"""The only door to the realised market, and the guard on it.

Two very different callers need the history:

* a **strategy**, through ``WeekContext``, must never see a row published after
  the current decision instant. If it could, every backtest result would be a
  lie and no amount of statistics would fix it.
* the **engine**, while settling a week, needs the realised price and demand of
  that week to pay for stock and serve customers. That is bookkeeping, not
  decision-making.

Rather than hoping callers behave, the two paths are separate methods with
different names:

``view()``
    Decision-facing. Filtered to ``issued_at <= as_of``, refuses to go past the
    harness cursor, and records the newest row timestamp it handed out so a test
    can assert nothing later was ever served.

``realised()``
    Engine-facing. The full series for one product. Named so that finding it in
    a strategy is an obvious mistake in review.

``LeakageError`` is the failure mode: loud, specific, and impossible to confuse
with a data problem.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from ration.forecast.base import as_utc


class LeakageError(RuntimeError):
    """A caller tried to read the market beyond the current decision instant."""


@dataclass
class TruthStore:
    """Wraps the realised market frame and meters access to it."""

    market: pd.DataFrame
    cursor: pd.Timestamp | None = None
    served_max_issued_at: pd.Timestamp | None = None
    n_views: int = 0
    _weeks: dict[str, tuple[date, ...]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        required = ("product", "week_start", "issued_at", "price_eur", "demand_kg")
        missing = [c for c in required if c not in self.market.columns]
        if missing:
            raise ValueError(f"market frame missing columns {missing}")

        self.market = self.market.sort_values(
            ["product", "week_start"], ignore_index=True
        )
        self._weeks = {
            str(product): tuple(group["week_start"])
            for product, group in self.market.groupby("product", sort=True)
        }

    # ------------------------------------------------------------------ weeks

    @property
    def products(self) -> tuple[str, ...]:
        return tuple(self._weeks)

    def weeks(self, product: str) -> tuple[date, ...]:
        """Every week start for ``product``, oldest first.

        Calendar information only: knowing that week 200 exists is not knowing
        what happens in it.
        """
        try:
            return self._weeks[product]
        except KeyError:
            raise KeyError(f"unknown product {product!r}, have {self.products}") from None

    def n_weeks(self, product: str) -> int:
        return len(self.weeks(product))

    # ------------------------------------------------------------------ cursor

    def set_cursor(self, as_of: pd.Timestamp | object) -> None:
        """Declare the current decision instant. Called once per decision."""
        self.cursor = as_utc(as_of)

    def reset(self) -> None:
        """Clear the cursor and the served-watermark, keeping the data."""
        self.cursor = None
        self.served_max_issued_at = None
        self.n_views = 0

    # --------------------------------------------------------------- decisions

    def view(self, as_of: pd.Timestamp | object, product: str | None = None) -> pd.DataFrame:
        """Rows visible at ``as_of``: decision-facing access.

        Raises ``LeakageError`` when ``as_of`` lies beyond the cursor the harness
        set, which is the signature of a strategy reaching forward in time.
        """
        requested = as_utc(as_of)
        if self.cursor is not None and requested > self.cursor:
            raise LeakageError(
                f"view({requested.isoformat()}) is beyond the current decision "
                f"instant {self.cursor.isoformat()}"
            )

        rows = self.market
        if product is not None:
            rows = rows.loc[rows["product"] == product]
        rows = rows.loc[rows["issued_at"] <= requested]

        self.n_views += 1
        if not rows.empty:
            newest = rows["issued_at"].max()
            if self.served_max_issued_at is None or newest > self.served_max_issued_at:
                self.served_max_issued_at = newest

        return rows.reset_index(drop=True)

    # ---------------------------------------------------------------- engine

    def realised(self, product: str) -> pd.DataFrame:
        """The full realised series for one product, oldest week first.

        Engine-facing only. The simulator must know each week's price and demand
        in order to settle it; nothing that makes a purchasing decision may call
        this.
        """
        rows = self.market.loc[self.market["product"] == product]
        if rows.empty:
            raise KeyError(f"unknown product {product!r}, have {self.products}")
        return rows.sort_values("week_start", ignore_index=True)

    def row_at(self, product: str, week: int) -> pd.Series:
        """The realised row for ``product`` at week index ``week``."""
        frame = self.realised(product)
        if not 0 <= week < len(frame):
            raise IndexError(
                f"week {week} out of range for {product!r} (0..{len(frame) - 1})"
            )
        return frame.iloc[week]
