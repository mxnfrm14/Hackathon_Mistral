"""Pre-registered metrics, the per-horizon table, and the blind guard.

Two things are proven here and nothing else:

* the three formulas are the ones in the brief, checked against hand-computed
  values rather than against themselves;
* the blind window cannot be read without ``BLIND=1``, at both the guard and the
  table level.

The formulas themselves live in ``ration.forecast.evaluate``; this file tests the
grouping, the verdict and the guard around them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ration.forecast.metrics import (
    BLIND_ENV_VAR,
    TARGET_COVERAGE,
    BlindWindowSealed,
    assert_blind_allowed,
    blind_allowed,
    blind_start_week,
    coverage_table,
    drop_blind_rows,
    make_slices,
    overall_verdict,
    pinball_total,
    score_by_horizon,
    summarise_by_model,
    verdict_by_product,
)


def _scored(**overrides: object) -> pd.DataFrame:
    """A small scored frame: two models, one product, two horizons."""
    rows = [
        # reference model is deliberately worse than the main model here.
        dict(
            model="main",
            product="leeks",
            variable="demand_kg",
            horizon_weeks=1,
            actual=10.0,
            p10=8.0,
            p50=10.0,
            p90=12.0,
        ),
        dict(
            model="main",
            product="leeks",
            variable="demand_kg",
            horizon_weeks=2,
            actual=11.0,
            p10=9.0,
            p50=11.0,
            p90=13.0,
        ),
        dict(
            model="seasonal_naive",
            product="leeks",
            variable="demand_kg",
            horizon_weeks=1,
            actual=10.0,
            p10=9.0,
            p50=13.0,
            p90=15.0,
        ),
        dict(
            model="seasonal_naive",
            product="leeks",
            variable="demand_kg",
            horizon_weeks=2,
            actual=11.0,
            p10=10.0,
            p50=15.0,
            p90=17.0,
        ),
    ]
    frame = pd.DataFrame(rows)
    for column, value in overrides.items():
        frame[column] = value
    return frame


def test_pinball_total_sums_the_three_quantiles() -> None:
    actual = np.array([10.0])
    total = pinball_total(actual, np.array([9.0]), np.array([10.0]), np.array([11.0]))
    # P10 correct-side, P50 exact, P90 correct-side: 0.1 + 0 + 0.1 of a 1.0 gap.
    assert total == pytest.approx(0.2)


def test_score_by_horizon_has_one_row_per_combination() -> None:
    table = score_by_horizon(_scored())
    assert len(table) == 4, "2 models x 2 horizons"
    assert set(table.columns) >= {
        "model",
        "product",
        "variable",
        "horizon_weeks",
        "mae",
        "pinball_total",
        "coverage",
        "n_scored",
    }


def test_perfect_forecast_scores_zero() -> None:
    perfect = pd.DataFrame(
        {
            "model": ["main"],
            "product": ["leeks"],
            "variable": ["demand_kg"],
            "horizon_weeks": [1],
            "actual": [10.0],
            "p10": [10.0],
            "p50": [10.0],
            "p90": [10.0],
        }
    )
    table = score_by_horizon(perfect)
    assert table["mae"].iloc[0] == pytest.approx(0.0)
    assert table["pinball_total"].iloc[0] == pytest.approx(0.0)
    assert table["coverage"].iloc[0] == pytest.approx(1.0)


def test_summarise_averages_over_horizons() -> None:
    summary = summarise_by_model(_scored())
    assert len(summary) == 2
    main = summary.loc[summary["model"] == "main"].iloc[0]
    assert main["mae"] == pytest.approx(0.0)
    assert main["n_scored"] == 2


def test_verdict_declares_the_better_model() -> None:
    verdicts = verdict_by_product(_scored(), main_model="main")
    assert len(verdicts) == 1
    row = verdicts.iloc[0]
    assert row["verdict"] == "beats"
    assert row["main_pinball"] < row["reference_pinball"]
    assert row["improvement_pct"] > 0.0


def test_verdict_is_not_a_win_when_scores_are_equal() -> None:
    frame = _scored()
    # Make the reference identical to the main model.
    reference = frame.loc[frame["model"] == "seasonal_naive"].copy()
    main = frame.loc[frame["model"] == "main"].copy()
    reference[["p10", "p50", "p90"]] = main[["p10", "p50", "p90"]].to_numpy()
    merged = pd.concat([main, reference], ignore_index=True)

    verdicts = verdict_by_product(merged, main_model="main")
    assert verdicts.iloc[0]["verdict"] == "does not beat", "a tie is not a win"


def test_verdict_reports_a_model_that_was_never_scored() -> None:
    verdicts = verdict_by_product(_scored(), main_model="ghost")
    assert verdicts.iloc[0]["verdict"] == "not scored"


def test_overall_verdict_summarises_wins() -> None:
    verdicts = verdict_by_product(_scored(), main_model="main")
    message = overall_verdict(verdicts)
    assert "beats seasonal_naive" in message
    assert "1 of 1" in message or "all 1" in message


def test_coverage_table_targets_eighty_percent() -> None:
    table = coverage_table(_scored())
    assert (table["target"] == TARGET_COVERAGE).all()
    assert set(table.columns) >= {"product", "horizon_weeks", "coverage", "gap"}


def test_blind_is_sealed_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(BLIND_ENV_VAR, raising=False)
    assert not blind_allowed()
    with pytest.raises(BlindWindowSealed, match="last six months"):
        assert_blind_allowed("scoring")


def test_blind_unseals_with_the_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(BLIND_ENV_VAR, "1")
    assert blind_allowed()
    assert_blind_allowed("scoring")  # must not raise


@pytest.mark.parametrize("value", ["0", "true", "", "yes"])
def test_blind_needs_exactly_one(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    """``BLIND=true`` is a plausible mistake, and it must not unseal anything."""
    monkeypatch.setenv(BLIND_ENV_VAR, value)
    assert not blind_allowed()


def test_slices_match_the_briefs_cut_points() -> None:
    slices = make_slices(157)
    assert slices["train"] == (0, 104), "two years"
    assert slices["validation"] == (104, 130), "half a year"
    assert slices["blind"] == (130, 157), "everything after"


def test_slices_refuse_a_history_too_short_to_cut() -> None:
    with pytest.raises(ValueError, match="need at least"):
        make_slices(80)


def test_blind_start_week_points_at_the_first_blind_week() -> None:
    weeks = [pd.Timestamp("2022-01-03").date()] + [
        pd.Timestamp("2022-01-03").date() + pd.Timedelta(weeks=step) for step in range(1, 157)
    ]
    start = blind_start_week(weeks)
    assert start == weeks[130]


def test_drop_blind_rows_removes_the_sealed_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(BLIND_ENV_VAR, raising=False)
    weeks = [pd.Timestamp("2022-01-03").date() + pd.Timedelta(weeks=step) for step in range(157)]
    scored = pd.DataFrame(
        {
            "model": ["main"] * 3,
            "product": ["leeks"] * 3,
            "variable": ["demand_kg"] * 3,
            "horizon_weeks": [1, 1, 1],
            "actual": [1.0, 1.0, 1.0],
            "p10": [0.5, 0.5, 0.5],
            "p50": [1.0, 1.0, 1.0],
            "p90": [1.5, 1.5, 1.5],
            "target_week": [weeks[10], weeks[100], weeks[140]],
        }
    )
    kept = drop_blind_rows(scored, weeks)
    assert len(kept) == 2, "the week at index 140 is in the blind window"
    assert weeks[140] not in set(kept["target_week"])


def test_drop_blind_rows_keeps_everything_when_unsealed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(BLIND_ENV_VAR, "1")
    weeks = [pd.Timestamp("2022-01-03").date() + pd.Timedelta(weeks=step) for step in range(157)]
    scored = pd.DataFrame(
        {
            "target_week": [weeks[10], weeks[140]],
            "actual": [1.0, 1.0],
        }
    )
    assert len(drop_blind_rows(scored, weeks)) == 2
