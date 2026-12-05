"""Build ``reports/backtest.md`` from a validation run.

The report is generated, never edited by hand, so the numbers in it always match
the code that produced them. Three sections:

* **headline table** — cost per kilo, waste and stockouts per strategy, each with
  a bootstrap interval and a difference against ``buy_as_needed``;
* **figures** — stock and price paths, written as plotly HTML that embeds its own
  JavaScript (``include_plotlyjs="directory"``), so opening the report offline
  works and nothing is fetched from a CDN;
* **honesty** — how many price episodes the period contained, what was *not*
  measured, and what would invalidate the conclusion.

The format is final. When the real data and the real model arrive, the tables
fill with different numbers and the prose still holds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ration.backtest.run import Slice, SliceReport
from ration.backtest.stats import (
    Interval,
    bootstrap_cost_per_kg,
    bootstrap_difference,
    cost_per_kg,
    placebo_p_value,
    summarise_placebo,
)
from ration.backtest.truth import TruthStore
from ration.config import (
    BOOTSTRAP_RESAMPLES,
    CONSUMPTION_LAG_WEEKS,
    EPISODE_THRESHOLD,
    EPISODE_TRAILING_WEEKS,
    FIGURES_DIR,
    PLACEBO_DRAWS,
    REPORTS_DIR,
    SEED,
)

PIPELINE = "pipeline"
PLACEBO = "placebo"


@dataclass
class HeadlineRow:
    strategy: str
    product: str
    cost_per_kg: Interval
    delta_vs_baseline: Interval | None
    kg_sold: float
    kg_wasted: float
    kg_stockout: float
    fill_rate: float


def _label(strategy: str) -> str:
    return strategy.replace("_", " ")


def _fmt_kg(value: float) -> str:
    return f"{value:,.0f}"


def _fmt_interval(interval: Interval) -> str:
    if not np.isfinite(interval.point):
        return "n/a"
    return f"{interval.point:.3f} [{interval.low:.3f}, {interval.high:.3f}]"


def _fmt_delta(interval: Interval | None) -> str:
    if interval is None:
        return "—"
    if not np.isfinite(interval.point):
        return "n/a"
    sign = "+" if interval.point > 0 else ""
    return (
        f"{sign}{interval.point:.3f} "
        f"[{interval.low:+.3f}, {interval.high:+.3f}]"
    )


def price_episodes(prices: np.ndarray, threshold: float = EPISODE_THRESHOLD,
                   trailing: int = EPISODE_TRAILING_WEEKS) -> int:
    """Weeks whose price sits more than ``threshold`` above its trailing mean.

    Counted, not modelled. It tells the reader how many genuine buying
    opportunities the window contained, so a flat result can be read as "nothing
    happened" rather than "the strategy failed".
    """
    prices = np.asarray(prices, dtype=float)
    if prices.size <= trailing:
        return 0
    episodes = 0
    for index in range(trailing, prices.size):
        window = prices[index - trailing : index]
        mean = float(np.mean(window))
        if mean > 0.0 and (prices[index] / mean) - 1.0 > threshold:
            episodes += 1
    return episodes


def collect_headlines(
    report: SliceReport,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
) -> list[HeadlineRow]:
    """Bootstrap every strategy/product pair, plus the paired difference."""
    baseline = report.baseline_report()
    rows: list[HeadlineRow] = []

    for name, strategy_report in report.strategies.items():
        for product in sorted(strategy_report.weekly["product"].unique()):
            weekly = strategy_report.weekly.loc[
                strategy_report.weekly["product"] == product
            ]
            cost = weekly["cost_eur"].to_numpy(dtype=float)
            sold = weekly["sold_kg"].to_numpy(dtype=float)
            interval = bootstrap_cost_per_kg(cost, sold, resamples=resamples, seed=seed)

            delta = None
            if name != report.baseline:
                base_weekly = baseline.weekly.loc[baseline.weekly["product"] == product]
                # Both strategies ran the same weeks, so align before pairing.
                merged = weekly.merge(
                    base_weekly,
                    on="week",
                    suffixes=("", "_base"),
                )
                delta = bootstrap_difference(
                    merged["cost_eur"].to_numpy(dtype=float),
                    merged["sold_kg"].to_numpy(dtype=float),
                    merged["cost_eur_base"].to_numpy(dtype=float),
                    merged["sold_kg_base"].to_numpy(dtype=float),
                    resamples=resamples,
                    seed=seed,
                )

            total = strategy_report.totals.loc[
                strategy_report.totals["product"] == product
            ].iloc[0]
            rows.append(
                HeadlineRow(
                    strategy=name,
                    product=product,
                    cost_per_kg=interval,
                    delta_vs_baseline=delta,
                    kg_sold=float(total["kg_sold"]),
                    kg_wasted=float(total["kg_wasted"]),
                    kg_stockout=float(total["kg_stockout"]),
                    fill_rate=float(total["fill_rate"]),
                )
            )
    return rows


def _headline_table(rows: list[HeadlineRow]) -> str:
    lines = [
        "| Strategy | Product | €/kg sold (95 % CI) | Δ vs buy as needed | kg sold "
        "| kg wasted | kg short | Fill rate |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {_label(row.strategy)} | {row.product} | {_fmt_interval(row.cost_per_kg)} "
            f"| {_fmt_delta(row.delta_vs_baseline)} | {_fmt_kg(row.kg_sold)} "
            f"| {_fmt_kg(row.kg_wasted)} | {_fmt_kg(row.kg_stockout)} "
            f"| {row.fill_rate:.0%} |"
        )
    return "\n".join(lines)


def _figure_stock(report: SliceReport, product: str, path: Path) -> Path | None:
    """Closing stock over the window, one line per strategy."""
    import plotly.graph_objects as go

    figure = go.Figure()
    any_series = False
    for name, strategy_report in report.strategies.items():
        weekly = strategy_report.weekly.loc[strategy_report.weekly["product"] == product]
        if weekly.empty:
            continue
        any_series = True
        figure.add_trace(
            go.Scatter(
                x=weekly["week"],
                y=weekly["closing_stock_kg"],
                mode="lines",
                name=_label(name),
            )
        )
    if not any_series:
        return None

    figure.update_layout(
        title=f"Closing stock — {product}",
        xaxis_title="Week index",
        yaxis_title="kg",
        template="plotly_white",
        height=380,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    # include_plotlyjs="directory" writes the library next to the file instead of
    # linking a CDN: the report must open with no network access.
    figure.write_html(str(path), include_plotlyjs="directory", full_html=True)
    return path


def _figure_prices(store: TruthStore, product: str, path: Path) -> Path | None:
    """Realised purchase price over the full history."""
    import plotly.graph_objects as go

    series = store.realised(product)
    if series.empty:
        return None

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=series["week_start"],
            y=series["price_eur"],
            mode="lines",
            name="purchase price",
        )
    )
    figure.update_layout(
        title=f"Purchase price — {product}",
        xaxis_title="Week",
        yaxis_title="€/kg",
        template="plotly_white",
        height=380,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(str(path), include_plotlyjs="directory", full_html=True)
    return path


def _episode_table(store: TruthStore, window: Slice) -> str:
    """Price episodes inside the measured window, not the whole history.

    Counting over all 156 weeks would overstate how many buying opportunities
    the reported slice actually contained.
    """
    lines = [
        "| Product | Weeks measured | Price episodes | Threshold |",
        "| --- | ---: | ---: | ---: |",
    ]
    total = 0
    for product in store.products:
        series = store.realised(product)
        prices = series["price_eur"].to_numpy(dtype=float)[window.start : window.stop]
        count = price_episodes(prices)
        total += count
        lines.append(
            f"| {product} | {prices.size} | {count} | >{EPISODE_THRESHOLD:.0%} "
            f"over {EPISODE_TRAILING_WEEKS} wk |"
        )
    lines.append(f"| **all** | | **{total}** | |")
    return "\n".join(lines)


def _placebo_section(
    report: SliceReport,
    placebo_costs: np.ndarray | None,
) -> str:
    if placebo_costs is None or not np.isfinite(placebo_costs).any():
        return (
            "Placebo distribution not computed for this run, so no p-value is "
            "reported. Run `make backtest` to include it."
        )

    mean, low, high = summarise_placebo(placebo_costs)
    pipeline = report.strategies.get(PIPELINE)
    if pipeline is None:
        return "Placebo distribution available but no pipeline strategy ran."

    point = cost_per_kg(
        pipeline.weekly["cost_eur"].to_numpy(dtype=float),
        pipeline.weekly["sold_kg"].to_numpy(dtype=float),
    )
    p_value = placebo_p_value(point, placebo_costs)

    verdict = (
        "the pipeline is unlikely to be an artefact of lucky timing"
        if p_value < 0.05
        else "the pipeline is not distinguishable from random timing"
    )
    return (
        f"Placebo €/kg over {len(placebo_costs)} seeded draws: mean "
        f"**{mean:.3f}**, 5–95 % range **[{low:.3f}, {high:.3f}]**. "
        f"Pipeline €/kg: **{point:.3f}**.\n\n"
        f"One-sided p-value P(placebo ≤ pipeline) = **{p_value:.3f}** — "
        f"{verdict}. Lower €/kg is better, so a small p-value is the "
        f"favourable direction."
    )


def _action_section(store: TruthStore, report: SliceReport) -> str:
    from ration.backtest.stats import action_table, confusion_counts

    pipeline = report.strategies.get(PIPELINE)
    baseline = report.strategies.get(report.baseline)
    if pipeline is None or baseline is None:
        return "Action/usefulness table not applicable to this run."

    blocks = []
    for product in sorted(pipeline.purchases):
        prices = store.realised(product)["price_eur"].to_numpy(dtype=float)
        table = action_table(
            pipeline.purchases.get(product, {}),
            baseline.purchases.get(product, {}),
            prices,
            lag_weeks=CONSUMPTION_LAG_WEEKS,
            lookahead_weeks=4,
        )
        if table.empty:
            blocks.append(f"**{product}** — the pipeline never acted on this product.")
            continue

        counts = confusion_counts(table["acted"], table["useful"])
        total = len(table)
        share = counts["acted_useful"] / total if total else 0.0
        blocks.append(
            f"**{product}** — acted on {total} weeks; "
            f"**{counts['acted_useful']}** were useful ({share:.0%}), "
            f"{counts['acted_useless']} were not. Buying early paid off when the "
            f"price now was below the price of the week it covered."
        )
    return "\n\n".join(blocks)


def _pooled_table(report: SliceReport, resamples: int) -> str:
    lines = [
        "| Strategy | €/kg sold (95 % CI) | kg wasted | kg short | Fill rate |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for name, strategy_report in report.strategies.items():
        total = strategy_report.totals.loc[
            strategy_report.totals["product"] == "all"
        ].iloc[0]
        interval = bootstrap_cost_per_kg(
            strategy_report.weekly["cost_eur"].to_numpy(dtype=float),
            strategy_report.weekly["sold_kg"].to_numpy(dtype=float),
            resamples=resamples,
        )
        lines.append(
            f"| {_label(name)} | {_fmt_interval(interval)} "
            f"| {_fmt_kg(float(total['kg_wasted']))} "
            f"| {_fmt_kg(float(total['kg_stockout']))} "
            f"| {float(total['fill_rate']):.0%} |"
        )
    return "\n".join(lines)


def build_report(
    report: SliceReport,
    store: TruthStore,
    out_path: Path | None = None,
    figures_dir: Path = FIGURES_DIR,
    placebo_costs: np.ndarray | None = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> Path:
    """Write the markdown report and its figures. Returns the markdown path."""
    out_path = Path(out_path or (REPORTS_DIR / "backtest.md"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    headlines = collect_headlines(report, resamples=resamples)
    window = report.slice

    figure_links: list[tuple[str, Path]] = []
    for product in store.products:
        stock_path = _figure_stock(report, product, figures_dir / f"stock_{product}.html")
        if stock_path is not None:
            figure_links.append((f"Stock — {product}", stock_path))
        price_path = _figure_prices(store, product, figures_dir / f"price_{product}.html")
        if price_path is not None:
            figure_links.append((f"Price — {product}", price_path))

    figure_lines = "\n".join(
        f"- [{title}]({path.relative_to(out_path.parent).as_posix()})"
        for title, path in figure_links
    )

    pooled_table = _pooled_table(report, resamples)

    content = f"""# Backtest report — {window.name} slice

Generated by `make backtest`. Do not edit by hand: rerun the target instead.

- Slice: **{window.name}**, weeks {window.start}–{window.stop - 1} ({window.n_weeks} weeks)
- Consumption lag: **{CONSUMPTION_LAG_WEEKS} week** — an order placed in week *W*
  covers week *W+{CONSUMPTION_LAG_WEEKS}*
- Bootstrap: **{resamples}** resamples, seed {SEED}
- Data: **synthetic** (`make synth`), so these numbers validate the engine, not the business

## Headline

{_headline_table(headlines)}

Pooled across products:

{pooled_table}

Δ is the paired bootstrap difference in €/kg against *buy as needed*: negative is
cheaper, i.e. better. An interval that straddles zero means the difference is not
established on this window.

## Pipeline versus placebo

{_placebo_section(report, placebo_costs)}

## Where the pipeline acted

{_action_section(store, report)}

## Figures

{figure_lines}

Each figure is a self-contained HTML file with plotly's JavaScript written
alongside it. Nothing is loaded from a CDN, so the report opens offline.

## Honesty

The parts that could make this report wrong, stated up front.

### Price episodes in the window

{_episode_table(store, window)}

An "episode" is a week whose price sits more than {EPISODE_THRESHOLD:.0%} above its
trailing {EPISODE_TRAILING_WEEKS}-week mean. It is a count, not a model: it says how
many moments existed where buying early could have paid, so a flat result can be
read correctly.

### What is not measured here

- **The blind slice.** The last six months are sealed behind `BLIND=1` and have not
  been looked at. Any number in this report comes from the validation window only.
- **Real prices.** The data is synthetic. The engine is what is being validated;
  the strategy ranking on real prices may differ.
- **Demand response to price.** Buyers are modelled as taking whatever they need at
  the posted price. A real shop would see demand react, which would change waste
  and stockout levels.
- **Holding cost beyond waste.** No refrigeration, labour, or capital cost is
  charged for carrying stock.
- **One product at a time.** Shelf capacity and cash are treated as per-product
  budgets, not a shared constraint.

### What would invalidate the conclusion

- a price/demand correlation much stronger than the synthetic one;
- shelf lives far shorter than the four days used for strawberries;
- a market where promotional windows are announced in advance, which would make
  the forecasting problem easier than modelled here.

### Why the numbers are trustworthy at all

- Every strategy received byte-identical `WeekContext` objects.
- `TruthStore` refuses to serve a row published after the decision instant, and
  records the newest timestamp it did serve; the test suite asserts it never
  exceeds the decision time.
- The placebo ran {PLACEBO_DRAWS} times with different seeds, so the pipeline is
  compared against a distribution, not a single lucky alternative.
"""

    out_path.write_text(content, encoding="utf-8")
    return out_path


def main() -> None:
    """``make backtest``: the validation slice only, never the blind one."""
    from ration.backtest.run import (
        default_clients,
        make_slices,
        placebo_distribution,
        run_slice,
    )
    from ration.synth.generate_market import GeneratorParams, read_market_csv

    params = GeneratorParams()
    market = read_market_csv()
    store = TruthStore(market)
    window = make_slices(min(store.n_weeks(p) for p in store.products))["validation"]

    clients = default_clients(market)
    report = run_slice(store, params, window, clients=clients)
    placebo_costs = placebo_distribution(
        store, params, window, clients, draws=PLACEBO_DRAWS
    )

    path = build_report(report, store, placebo_costs=placebo_costs)
    pooled = report.baseline_report().totals
    pooled = pooled.loc[pooled["product"] == "all"].iloc[0]
    print(
        f"{window.name} slice, weeks {window.start}-{window.stop - 1}: "
        f"baseline {pooled['cost_per_kg_eur']:.3f} EUR/kg -> {path}"
    )


if __name__ == "__main__":
    main()
