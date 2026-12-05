"""``make forecast``: score every model, publish the latest forecast, write the report.

The output is ``reports/forecast_quality.md`` — a product × model table with the
metrics the brief pre-registers, a coverage table, a per-product verdict, and the
latest 8-week forecast for every product and both variables. A CSV of that last
table lands next to it for anyone who wants the numbers rather than the prose.

Two rules shape what the report may contain:

* it is built from the **validation** slice only. The blind window is filtered
  out at the source, so no code path in this module can print a number from the
  last six months, whether or not ``BLIND`` is set;
* every number in it is produced by the code in this package, in one run, from a
  fixed seed. Regenerating it on the same checkout gives a byte-identical file,
  which is what makes a diff in review meaningful.

The format is final. When the real model replaces the stub, the tables fill with
different numbers and the prose still holds.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ration.config import REPORTS_DIR
from ration.forecast.base import FORECAST_COLUMNS
from ration.forecast.baselines import (
    PersistenceClient,
    SeasonalNaiveClient,
    SpotClient,
)
from ration.forecast.evaluate import collect_predictions
from ration.forecast.history import HistorySource, load_history_with_source
from ration.forecast.metrics import (
    blind_allowed,
    blind_start_week,
    coverage_table,
    make_slices,
    overall_verdict,
    score_by_horizon,
    summarise_by_model,
    verdict_by_product,
)
from ration.forecast.quantiles import ResidualCalibrator, rolling_origins
from ration.forecast.stub import StubForecastClient
from ration.forecast.timestral import describe_case

# How many weekly targets a forecast produces, per the brief.
HORIZON_WEEKS = 8

# Products the report covers.
PRODUCTS: tuple[str, ...] = ("strawberries", "leeks", "flour")

# The reference the main model has to beat, and the baselines shown alongside.
REFERENCE_MODEL = "seasonal_naive"

REPORT_NAME = "forecast_quality.md"
LATEST_CSV_NAME = "forecast_latest.csv"
PER_HORIZON_CSV_NAME = "forecast_by_horizon.csv"


@dataclass(frozen=True)
class ForecastRun:
    """Everything one ``make forecast`` produces, before it is rendered."""

    scored: pd.DataFrame
    source: HistorySource
    case: dict[str, object]
    latest: pd.DataFrame
    calibrators: dict[str, ResidualCalibrator]
    origins: list
    skipped_origins: int = 0


def _issued_at_by_week(history: pd.DataFrame, product: str) -> dict:
    rows = history.loc[history["product"] == product]
    return dict(zip(rows["week_start"], rows["issued_at"], strict=True))


def _validation_origins(
    history: pd.DataFrame, product: str, horizon_weeks: int
) -> list:
    """Rolling-origin decision instants used to *score* on validation.

    A cutoff every two months, and never so late that the horizon would run past
    the end of validation: an origin whose targets fall into the blind window
    would score the sealed slice by the back door.
    """
    weeks = _weeks_of(history, product)
    slices = make_slices(len(weeks))
    start, stop = slices["validation"]
    # Leave room for the horizon so no target leaves the validation window.
    usable_stop = min(stop, len(weeks)) - horizon_weeks
    if usable_stop <= start:
        raise ValueError(
            "the validation slice is too short to hold a "
            f"{horizon_weeks}-week horizon; widen it or shorten the horizon"
        )
    issued_at = _issued_at_by_week(history, product)
    return [pd.Timestamp(issued_at[week]) for week in rolling_origins(weeks[start:usable_stop])]


def _calibration_origins(
    history: pd.DataFrame, product: str, horizon_weeks: int
) -> list:
    """Decision instants whose residuals fit the quantile calibration.

    Wider than the scoring window on purpose. A 26-week validation slice with an
    8-week horizon yields two usable cutoffs, and the 10th percentile of two
    numbers is the minimum, not a percentile — so calibrating strictly inside
    validation would leave every band on the fallback path. The residuals are
    therefore collected over every week before the blind window, which is the
    same "train + validation only" envelope the brief allows metrics in.

    The consequence is documented in ``docs/METHODOLOGY.md``: the calibrator sees
    train weeks, so it is not an out-of-sample estimate of its own accuracy. The
    *scoring* stays on validation, which is what the verdict is computed from.
    """
    weeks = _weeks_of(history, product)
    slices = make_slices(len(weeks))
    usable_stop = slices["blind"][0] - horizon_weeks
    if usable_stop <= 0:
        raise ValueError(
            f"{product}: no week before the blind window leaves room for a "
            f"{horizon_weeks}-week horizon"
        )
    issued_at = _issued_at_by_week(history, product)
    return [pd.Timestamp(issued_at[week]) for week in rolling_origins(weeks[:usable_stop])]


def _weeks_of(history: pd.DataFrame, product: str) -> list:
    rows = history.loc[history["product"] == product]
    return list(rows.sort_values("week_start")["week_start"])


def _clients(history: pd.DataFrame, calibrators: dict[str, ResidualCalibrator]) -> list:
    """Every model the report scores, each with its own residual calibration.

    The main model is the one this checkout can actually run: Timestral when the
    SDK and a key are present, the stub oracle otherwise. The baselines are
    always present, because they are the floor the main model has to clear.
    """

    def calibrator_for(name: str) -> ResidualCalibrator:
        # A model with no scored history gets an empty calibrator, which falls
        # back to the series' own naive errors rather than borrowing another
        # model's residuals.
        return calibrators.get(name, ResidualCalibrator())

    clients = [
        PersistenceClient(history, calibrator=calibrator_for("persistence")),
        SeasonalNaiveClient(history, calibrator=calibrator_for("seasonal_naive")),
        SpotClient(history, calibrator=calibrator_for("spot")),
    ]
    main = _main_client(history, calibrator_for(_main_name_for_case()))
    return [main, *clients, StubForecastClient(history)]


def _main_name_for_case() -> str:
    """The ``source`` tag the main client will emit, before it is constructed."""
    case = describe_case()
    return {"A": "timestral", "B": "timestral", "C": "stub"}[str(case["case"])]


def _main_client(history: pd.DataFrame, calibrator: ResidualCalibrator):
    """The main model, per the case detected at import time."""
    case = describe_case()
    if case["case"] == "A":
        import importlib

        module_name, _, attribute = str(case["teammate_adapter"]).rpartition(".")
        adapter = getattr(importlib.import_module(module_name), attribute)
        return adapter(history, calibrator=calibrator)
    if case["case"] == "B":
        from ration.forecast.timestral import TimestralClient

        return TimestralClient(history, calibrator=calibrator)
    return StubForecastClient(history)


def _calibrate(
    history: pd.DataFrame, products: tuple[str, ...], horizon_weeks: int
) -> tuple[dict[str, ResidualCalibrator], list, int]:
    """Fit residual quantiles per model, over a rolling origin.

    One calibrator per model is the point: residuals are a property of *that*
    model, so folding persistence's errors into the seasonal-naive band would
    misstate both.

    Origins a model cannot answer are skipped rather than fatal. ``seasonal_naive``
    has no reference week before week 52, and a real model may decline a date it
    was never trained for; neither should abort a report about the models that
    could answer. The count of skipped cutoffs is returned so the report can say
    how much evidence actually went in.
    """
    origins = _calibration_origins(history, products[0], horizon_weeks)
    calibrators: dict[str, ResidualCalibrator] = {}
    skipped = 0
    for client in (
        PersistenceClient(history),
        SeasonalNaiveClient(history),
        SpotClient(history),
    ):
        chunks = []
        for origin in origins:
            try:
                chunks.append(
                    collect_predictions(
                        clients=[client],
                        truth=history,
                        origin_weeks=[origin],
                        products=list(products),
                        variables=["demand_kg", "purchase_price_eur"],
                        horizon_weeks=horizon_weeks,
                    )
                )
            except ValueError:
                skipped += 1
        calibrators[client.name] = (
            ResidualCalibrator.from_predictions(pd.concat(chunks, ignore_index=True))
            if chunks
            else ResidualCalibrator()
        )
    return calibrators, origins, skipped


def _drop_blind(scored: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Filter the blind window out, unconditionally.

    ``make forecast`` never reports the blind slice, so this is not the same
    guard as ``metrics.assert_blind_allowed``: it applies even when ``BLIND=1``
    is set, because the published report is not the place to unseal it.
    """
    weeks = list(
        history.loc[history["product"] == PRODUCTS[0]].sort_values("week_start")["week_start"]
    )
    start = blind_start_week(weeks)
    if start is None or "target_week" not in scored.columns:
        return scored
    kept = scored.loc[pd.to_datetime(scored["target_week"]).dt.date < start]
    return kept.reset_index(drop=True)


def _latest_issued_at(history: pd.DataFrame, product: str, horizon_weeks: int) -> pd.Timestamp:
    """The newest decision instant whose whole horizon lands inside the history.

    Not simply the last row. The stub oracle reads the generator's realised
    future, so it cannot answer for weeks the history does not contain; asking it
    to would raise instead of producing a table. Leaving ``horizon_weeks`` of
    history behind the origin makes the latest forecast answerable by every
    client in the report, which is what makes the rows comparable.

    A real model that extrapolates beyond the observed series could be asked at
    the very last week instead. That is a one-line change here, and it is
    deliberately not taken: a table where one client's rows come from a different
    origin than the others would be read as a comparison that it is not.
    """
    rows = history.loc[history["product"] == product].sort_values("week_start")
    if len(rows) <= horizon_weeks:
        raise ValueError(
            f"{product}: only {len(rows)} weeks of history, need more than "
            f"horizon_weeks={horizon_weeks} to place an origin"
        )
    origin_row = rows.iloc[-1 - horizon_weeks]
    return pd.Timestamp(origin_row["issued_at"])


def _latest_forecast(
    history: pd.DataFrame,
    calibrators: dict[str, ResidualCalibrator],
    horizon_weeks: int,
    products: tuple[str, ...] = PRODUCTS,
) -> pd.DataFrame:
    """The 8-week forecast from the newest decision instant the history allows."""
    main = _main_client(history, calibrators.get(_main_name_for_case(), ResidualCalibrator()))
    frames = []
    for product in products:
        issued_at = _latest_issued_at(history, product, horizon_weeks)
        for variable in ("demand_kg", "purchase_price_eur"):
            frames.append(
                main.forecast(product, variable, issued_at, horizon_weeks)
            )
    return pd.concat(frames, ignore_index=True).loc[:, list(FORECAST_COLUMNS)]


def run(horizon_weeks: int = HORIZON_WEEKS) -> ForecastRun:
    """Score every model on validation and build the latest forecast."""
    history, source = load_history_with_source()
    calibrators, _, skipped = _calibrate(history, PRODUCTS, horizon_weeks)

    # Scoring stays on validation, which is what the verdict is computed from.
    origins = _validation_origins(history, PRODUCTS[0], horizon_weeks)
    clients = _clients(history, calibrators)
    scored = collect_predictions(
        clients=clients,
        truth=history,
        origin_weeks=origins,
        products=list(PRODUCTS),
        variables=["demand_kg", "purchase_price_eur"],
        horizon_weeks=horizon_weeks,
    )
    scored = _drop_blind(scored, history)
    if scored.empty:
        raise ValueError("every prediction fell in the blind window; widen validation")

    return ForecastRun(
        scored=scored,
        source=source,
        case=describe_case(),
        latest=_latest_forecast(history, calibrators, horizon_weeks),
        calibrators=calibrators,
        origins=origins,
        skipped_origins=skipped,
    )


def _fmt(value: float, digits: int = 3) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def _table(frame: pd.DataFrame, columns: list[str], headers: list[str]) -> list[str]:
    """A markdown table, right-aligned on numbers."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in frame.loc[:, columns].itertuples(index=False):
        cells = [str(value) for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render(run_result: ForecastRun, horizon_weeks: int = HORIZON_WEEKS) -> str:
    """The full markdown report, as a string."""
    summary = summarise_by_model(run_result.scored)
    per_horizon = score_by_horizon(run_result.scored)
    coverage = coverage_table(run_result.scored)
    main_name = _main_name(run_result.scored)
    verdicts = verdict_by_product(run_result.scored, main_model=main_name)

    lines: list[str] = []
    lines.append("# Forecast quality")
    lines.append("")
    lines.append(
        "Generated by `make forecast`. Every number below comes from this run, on "
        f"synthetic data, with an {horizon_weeks}-week horizon and quantiles "
        "calibrated on empirical residuals. Do not edit this file by hand."
    )
    lines.append("")

    lines.append("## What ran")
    lines.append("")
    lines.append(f"- **History**: {run_result.source}")
    case = run_result.case
    lines.append(
        f"- **Decision-tree case**: {case['case']} — "
        f"teammate adapter: `{case['teammate_adapter'] or 'none'}`, "
        f"`mistralai` installed: {case['mistralai_installed']}, "
        f"API key present: {case['api_key_present']}, "
        f"starter kit present: {case['starter_kit_present']}"
    )
    lines.append(f"- **Main model**: `{main_name}`")
    lines.append(
        f"- **Scoring origins**: {len(run_result.origins)} cutoffs, one every two "
        "months, all inside the validation slice"
    )
    lines.append(
        f"- **Calibration**: {_calibration_size(run_result.calibrators)} series × horizon "
        "error distributions, one calibrator per model, fitted on every week before "
        f"the blind window; {run_result.skipped_origins} cutoffs skipped because a "
        "model could not answer them"
    )
    lines.append(
        f"- **Blind window**: {blind_allowed() and 'unsealed by BLIND=1' or 'sealed'}"
        " — this report never covers it regardless"
    )
    lines.append("")

    lines.append("## Verdict")
    lines.append("")
    lines.append(
        f"**Does the main model beat `{REFERENCE_MODEL}` on pinball loss?** "
        f"{overall_verdict(verdicts)}."
    )
    lines.append("")
    table = pd.DataFrame(
        {
            "Product": verdicts["product"],
            "Variable": verdicts["variable"],
            "Main pinball": verdicts["main_pinball"].map(_fmt),
            f"{REFERENCE_MODEL} pinball": verdicts["reference_pinball"].map(_fmt),
            "Improvement": verdicts["improvement_pct"].map(
                lambda value: "—" if not np.isfinite(value) else f"{value:+.1f} %"
            ),
            "Verdict": verdicts["verdict"],
        }
    )
    lines.extend(
        _table(
            table,
            list(table.columns),
            list(table.columns),
        )
    )
    lines.append("")

    lines.append("## Cost and accuracy by product and model")
    lines.append("")
    lines.append(
        "Pinball is summed over q ∈ {0.1, 0.5, 0.9} and averaged over horizons. "
        "Lower is better on every column except coverage, which should sit near 0.80."
    )
    lines.append("")
    headline = pd.DataFrame(
        {
            "Product": summary["product"],
            "Variable": summary["variable"],
            "Model": summary["model"],
            "MAE": summary["mae"].map(_fmt),
            "Pinball P10": summary["pinball_p10"].map(_fmt),
            "Pinball P50": summary["pinball_p50"].map(_fmt),
            "Pinball P90": summary["pinball_p90"].map(_fmt),
            "Pinball total": summary["pinball_total"].map(_fmt),
            "Coverage": summary["coverage"].map(_fmt),
            "Rows": summary["n_scored"].astype(int),
        }
    )
    lines.extend(_table(headline, list(headline.columns), list(headline.columns)))
    lines.append("")

    lines.append("## Accuracy by horizon")
    lines.append("")
    lines.append(
        "An average hides a model that is good at h = 1 and useless at h = 8. "
        "This is where that shows. Only the main model and the reference are "
        f"tabulated here; every model × horizon pair is in `{PER_HORIZON_CSV_NAME}`."
    )
    lines.append("")
    shown = per_horizon.loc[
        per_horizon["model"].isin([main_name, REFERENCE_MODEL])
    ]
    horizon_table = pd.DataFrame(
        {
            "Product": shown["product"],
            "Variable": shown["variable"],
            "Model": shown["model"],
            "h": shown["horizon_weeks"].astype(int),
            "MAE": shown["mae"].map(_fmt),
            "Pinball total": shown["pinball_total"].map(_fmt),
        }
    )
    lines.extend(_table(horizon_table, list(horizon_table.columns), list(horizon_table.columns)))
    lines.append("")

    lines.append("## Interval coverage")
    lines.append("")
    lines.append(
        "Share of realisations inside [P10, P90], per horizon. A nominal 80 % "
        "interval that covers 50 % is lying, whatever its MAE."
    )
    lines.append("")
    cov_table = pd.DataFrame(
        {
            "Product": coverage["product"],
            "h": coverage["horizon_weeks"].astype(int),
            "Coverage": coverage["coverage"].map(_fmt),
            "Target": coverage["target"].map(_fmt),
            "Gap": coverage["gap"].map(lambda value: f"{value:+.3f}"),
            "Rows": coverage["n_scored"].astype(int),
        }
    )
    lines.extend(_table(cov_table, list(cov_table.columns), list(cov_table.columns)))
    lines.append("")

    lines.append(f"## Latest forecast ({horizon_weeks} weeks, main model)")
    lines.append("")
    latest = run_result.latest
    issued = latest["issued_at"].max()
    lines.append(
        f"Produced at `{pd.Timestamp(issued).isoformat()}` by `{main_name}`, "
        f"source tag `{latest['source'].iloc[0]}`."
    )
    lines.append("")
    latest_table = pd.DataFrame(
        {
            "Product": latest["product"],
            "Variable": latest["variable"],
            "Week": latest["target_week"].astype(str),
            "P10": latest["p10"].map(lambda value: f"{value:.2f}"),
            "P50": latest["p50"].map(lambda value: f"{value:.2f}"),
            "P90": latest["p90"].map(lambda value: f"{value:.2f}"),
        }
    )
    lines.extend(_table(latest_table, list(latest_table.columns), list(latest_table.columns)))
    lines.append("")

    lines.append("## Honesty")
    lines.append("")
    lines.append(
        "- The data is **synthetic**: a fixed seed, a fixed generator, three "
        "products. It exercises the pipeline, it does not describe a real market."
    )
    lines.append(
        "- The stub oracle is scored alongside the baselines as a **quality "
        "ceiling**. It reads the generator's own future, so it is not a model and "
        "must never be shipped; if an honest model cannot beat it, the model is "
        "the problem."
    )
    if case["case"] == "B":
        lines.append(
            "- The main model is a **Timestral client with a stubbed transport**: "
            "no endpoint is documented in this repository, so none was invented. "
            "Its rows do not appear in the tables until the transport is filled "
            "in — see `docs/DECISIONS.md`."
        )
    lines.append(
        "- Quantiles are **residual-calibrated**, never a gaussian sigma band: "
        "food prices have asymmetric tails because promotions cut hard and briefly."
    )
    lines.append(
        "- The **blind window is excluded from this report by construction**. "
        "`BLIND=1` unseals it for a deliberate run; it does not change what "
        "`make forecast` publishes."
    )
    lines.append(
        "- Forecasts on flour use the **two-regime V2 model** (base price × promo "
        "depth). Fruits and vegetables stay on the direct V1 path. If a real "
        "promotion log appears at `data/metro_promos.csv`, its depths override the "
        "predicted ones."
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def _calibration_size(calibrators: dict[str, ResidualCalibrator]) -> int:
    return sum(len(calibrator.errors) for calibrator in calibrators.values())


def _main_name(scored: pd.DataFrame) -> str:
    """The model named as the main one: everything that is not a baseline or stub."""
    known = {"persistence", "seasonal_naive", "spot", "stub"}
    candidates = [
        str(model) for model in scored["model"].unique() if str(model) not in known
    ]
    if not candidates:
        return "stub"
    return sorted(candidates)[0]


def write(
    out_dir: Path | str = REPORTS_DIR,
    horizon_weeks: int = HORIZON_WEEKS,
) -> list[Path]:
    """Run everything and write the report plus its two CSV companions."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_result = run(horizon_weeks)
    report_path = out_dir / REPORT_NAME
    report_path.write_text(render(run_result, horizon_weeks), encoding="utf-8")

    latest = run_result.latest.copy()
    latest["issued_at"] = latest["issued_at"].map(
        lambda stamp: pd.Timestamp(stamp).tz_convert("UTC").isoformat()
    )
    latest_path = out_dir / LATEST_CSV_NAME
    latest.to_csv(latest_path, index=False)

    # The full per-horizon table, which is too long to read in the report.
    horizon_path = out_dir / PER_HORIZON_CSV_NAME
    score_by_horizon(run_result.scored).to_csv(horizon_path, index=False)
    return [report_path, latest_path, horizon_path]


def main() -> int:
    for path in write():
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
