"""Case A: the team's Timestral client exists, and this module only adapts it.

The claims under test are the ones that make the adapter worth having and the
ones a future edit could quietly break:

* the case is detected as **A**, naming the team's client, and the detection
  touches no network;
* their four-column frame comes back as this module's nine-column one, with the
  numbers copied and never recomputed;
* the model's own quantiles survive the trip, because Timestral serves them
  natively and residual calibration must not be layered on top;
* a client that names itself (``timestral_events`` vs ``timestral``) keeps its
  own name, so the report can compare the two variants.

Everything here is offline. The team's client is driven through
``httpx.MockTransport``, which is the same fixture style their own
``tests/test_timestral.py`` uses, so no test needs a server or a key.
"""

from __future__ import annotations

import json

import httpx
import numpy as np
import pandas as pd
import pytest

from ration.forecast.base import (
    CORE_COLUMNS,
    FORECAST_COLUMNS,
    enrich_frame,
    validate_forecast_frame,
)
from ration.forecast.stub import StubForecastClient
from ration.forecast.timestral import TimestralForecastClient
from ration.forecast.timestral_adapter import (
    DEFAULT_SOURCE,
    TEAM_CLIENT_ATTRIBUTE,
    TimestralAdapter,
    default_client,
    describe_case,
    team_client_class,
)

# The 21 levels the API serves, as their client reads them.
LEVELS = [
    0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
    0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99,
]  # fmt: skip

HORIZON = 4
FLOUR = "flour"
PRICE = "purchase_price_eur"
DEMAND = "demand_kg"


def fake_api(sent: list[dict], status: int = 200) -> httpx.Client:
    """Answer like the real API: quantile q is ``last + 100*q + step``."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)
        if status != 200:
            return httpx.Response(status, text="boom")
        last = next(v for v in reversed(body["values"]) if v is not None)
        h = body["prediction_length"]
        quantiles = [[last + 100 * q + step for q in LEVELS] for step in range(h)]
        median = [row[LEVELS.index(0.5)] for row in quantiles]
        return httpx.Response(
            200,
            json={
                "quantile_levels": LEVELS,
                "median": [median],
                "quantiles": [quantiles],
            },
        )

    return httpx.Client(transport=httpx.MockTransport(handler), base_url="http://fake")


def history(weeks: list[str], values: list[float]) -> pd.DataFrame:
    """A market frame with just enough columns for ``visible_rows``."""
    week_start = pd.to_datetime(weeks).date
    return pd.DataFrame(
        {
            "product": FLOUR,
            "week_start": week_start,
            "issued_at": [
                pd.Timestamp(w, tz="UTC") + pd.Timedelta(hours=6) for w in weeks
            ],
            "demand_kg": values,
            "price_eur": values,
        }
    )


@pytest.fixture
def hist() -> pd.DataFrame:
    return history(
        ["2025-01-06", "2025-01-13", "2025-01-20", "2025-01-27"], [10, 20, 30, 40]
    )


@pytest.fixture
def origin() -> pd.Timestamp:
    # The decision instant of the last observed week: the normal case.
    return pd.Timestamp("2025-01-27 06:00", tz="UTC")


def adapter(hist: pd.DataFrame, sent: list[dict] | None = None, **kwargs):
    """An adapter around the team's client, wired to a fake API."""
    sent = [] if sent is None else sent
    client = TimestralForecastClient(hist, http=fake_api(sent), **kwargs)
    return TimestralAdapter(hist, client=client)


# ---------------------------------------------------------------------------
# Case detection
# ---------------------------------------------------------------------------


def test_the_team_client_is_importable_so_the_case_is_a() -> None:
    assert team_client_class() is TimestralForecastClient
    report = describe_case()
    assert report["case"] == "A"
    assert report["teammate_adapter"] == (
        "ration.forecast.timestral." + TEAM_CLIENT_ATTRIBUTE
    )
    assert report["starter_kit_present"] is True


def test_detection_does_not_probe_the_network() -> None:
    """``make test`` must not depend on a server being up."""
    report = describe_case()
    assert report["reachability"] == "not probed"
    # The URLs are reported as configured, not as reachable.
    assert isinstance(report["base_urls"], list)
    assert all(isinstance(url, str) for url in report["base_urls"])


def test_the_case_report_carries_no_secret() -> None:
    report = describe_case()
    for value in report.values():
        if isinstance(value, str):
            assert "sk-" not in value
            assert len(value) < 200


def test_default_client_is_the_adapter_on_case_a(hist: pd.DataFrame) -> None:
    client = default_client(hist)
    assert isinstance(client, TimestralAdapter)


def test_default_client_falls_back_to_the_stub_without_the_team_client(
    hist: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "ration.forecast.timestral_adapter.team_client_class", lambda: None
    )
    assert isinstance(default_client(hist), StubForecastClient)


# ---------------------------------------------------------------------------
# The adapter's contract
# ---------------------------------------------------------------------------


def test_the_adapter_returns_the_nine_column_contract(hist, origin) -> None:
    frame = adapter(hist).forecast(FLOUR, PRICE, origin, HORIZON)

    assert list(frame.columns) == list(FORECAST_COLUMNS)
    assert len(frame) == HORIZON
    validate_forecast_frame(frame, HORIZON)
    assert (frame["p10"] <= frame["p50"]).all()
    assert (frame["p50"] <= frame["p90"]).all()


def test_the_adapter_stamps_the_metadata_the_model_cannot_know(hist, origin) -> None:
    frame = adapter(hist).forecast(FLOUR, PRICE, origin, HORIZON)

    assert set(frame["product"]) == {FLOUR}
    assert set(frame["variable"]) == {PRICE}
    assert all(frame["issued_at"] == origin)
    assert all(frame["model_size"] != ""), "a row should name the model that made it"


def test_the_numbers_are_copied_not_recomputed(hist, origin) -> None:
    """The adapter must not alter a single quantile the model produced."""
    team = TimestralForecastClient(hist, use_events=False, http=fake_api([]))
    core = team.forecast(FLOUR, PRICE, origin, HORIZON)
    enriched = TimestralAdapter(hist, client=team).forecast(
        FLOUR, PRICE, origin, HORIZON
    )

    for column in CORE_COLUMNS:
        np.testing.assert_allclose(
            pd.to_numeric(enriched[column], errors="coerce"),
            pd.to_numeric(core[column], errors="coerce"),
        )


def test_native_quantiles_survive_the_adapter(hist, origin) -> None:
    """Timestral serves its own band; residual calibration must not overwrite it."""
    team = TimestralForecastClient(hist, use_events=False, http=fake_api([]))
    core = team.forecast(FLOUR, PRICE, origin, HORIZON)

    # The fake API's band is wide by construction, so a re-derived gaussian band
    # would be visibly narrower.
    enriched = TimestralAdapter(hist, client=team).forecast(
        FLOUR, PRICE, origin, HORIZON
    )
    np.testing.assert_allclose(enriched["p10"], core["p10"])
    np.testing.assert_allclose(enriched["p90"], core["p90"])
    assert (enriched["p90"] - enriched["p10"]).gt(0).all()


def test_a_calibrator_is_accepted_but_not_applied(hist, origin) -> None:
    """Accepted for signature uniformity; native quantiles take precedence."""
    from ration.forecast.quantiles import ResidualCalibrator

    def team() -> TimestralForecastClient:
        return TimestralForecastClient(hist, use_events=False, http=fake_api([]))

    with_calibrator = TimestralAdapter(
        hist, client=team(), calibrator=ResidualCalibrator()
    )
    without = TimestralAdapter(hist, client=team())
    pd.testing.assert_frame_equal(
        with_calibrator.forecast(FLOUR, PRICE, origin, HORIZON),
        without.forecast(FLOUR, PRICE, origin, HORIZON),
    )


def test_the_client_keeps_its_own_name(hist) -> None:
    """The events variant is a different model and must say so."""
    with_events = TimestralForecastClient(hist, use_events=True, http=fake_api([]))
    without = TimestralForecastClient(hist, use_events=False, http=fake_api([]))

    assert TimestralAdapter(hist, client=with_events).name == "timestral_events"
    assert TimestralAdapter(hist, client=without).name == "timestral"


def test_the_adapter_source_is_a_known_source(hist, origin) -> None:
    frame = adapter(hist).forecast(FLOUR, PRICE, origin, HORIZON)
    # validate_forecast_frame already rejects an unknown source; assert the
    # specific value so a rename shows up here too.
    assert set(frame["source"]) <= {"timestral", "timestral_events"}
    assert DEFAULT_SOURCE == "timestral"


def test_every_variable_is_forecast_the_same_way(hist, origin) -> None:
    client = adapter(hist)
    for variable in (DEMAND, PRICE):
        frame = client.forecast(FLOUR, variable, origin, HORIZON)
        validate_forecast_frame(frame, HORIZON)
        assert set(frame["variable"]) == {variable}


# ---------------------------------------------------------------------------
# Anti-leakage at this seam
# ---------------------------------------------------------------------------


def test_the_adapter_only_sends_rows_the_decision_may_read(hist) -> None:
    sent: list[dict] = []
    origin = pd.Timestamp("2025-01-20 06:00", tz="UTC")

    adapter(hist, sent=sent).forecast(FLOUR, DEMAND, origin, HORIZON)

    assert sent[0]["values"] == [10.0, 20.0, 30.0], "the 40 was issued later"


def test_truncating_the_history_leaves_the_payload_unchanged(hist) -> None:
    origin = pd.Timestamp("2025-01-20 06:00", tz="UTC")

    full_sent: list[dict] = []
    adapter(hist, sent=full_sent).forecast(FLOUR, DEMAND, origin, HORIZON)

    truncated = hist.loc[hist["issued_at"] <= origin].reset_index(drop=True)
    short_sent: list[dict] = []
    adapter(truncated, sent=short_sent).forecast(FLOUR, DEMAND, origin, HORIZON)

    assert full_sent[0]["values"] == short_sent[0]["values"]


def test_a_future_row_cannot_reach_the_payload(hist) -> None:
    """Poisoning the future must not change the forecast."""
    origin = pd.Timestamp("2025-01-20 06:00", tz="UTC")
    poisoned = hist.copy()
    poisoned.loc[poisoned["issued_at"] > origin, ["demand_kg", "price_eur"]] = 9999.0

    clean_sent: list[dict] = []
    poisoned_sent: list[dict] = []
    adapter(hist, sent=clean_sent).forecast(FLOUR, DEMAND, origin, HORIZON)
    adapter(poisoned, sent=poisoned_sent).forecast(FLOUR, DEMAND, origin, HORIZON)

    assert clean_sent[0]["values"] == poisoned_sent[0]["values"]
    assert 9999.0 not in poisoned_sent[0]["values"]


def test_an_api_error_is_reported_against_the_client(hist, origin) -> None:
    from ration.forecast.timestral import TimestralError

    client = TimestralForecastClient(hist, use_events=False, http=fake_api([], status=500))
    with pytest.raises(TimestralError, match="HTTP 500"):
        TimestralAdapter(hist, client=client).forecast(FLOUR, PRICE, origin, HORIZON)


def test_the_adapter_refuses_to_invent_a_client_when_none_exists(
    hist: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "ration.forecast.timestral_adapter.team_client_class", lambda: None
    )
    with pytest.raises(ImportError, match="not on case A"):
        TimestralAdapter(hist)


# ---------------------------------------------------------------------------
# enrich_frame, the primitive the adapter is built on
# ---------------------------------------------------------------------------


def test_enrich_frame_adds_metadata_and_keeps_the_numbers() -> None:
    core = pd.DataFrame(
        {
            "target_week": [pd.Timestamp("2025-02-03").date(), pd.Timestamp("2025-02-10").date()],
            "p10": [1.0, 2.0],
            "p50": [1.5, 2.5],
            "p90": [2.0, 3.0],
        }
    )
    issued = pd.Timestamp("2025-01-27 06:00", tz="UTC")

    enriched = enrich_frame(
        core,
        product=FLOUR,
        variable=PRICE,
        issued_at=issued,
        source="timestral",
        model_size="209M",
    )

    assert list(enriched.columns) == list(FORECAST_COLUMNS)
    np.testing.assert_allclose(enriched["p50"], core["p50"])
    assert set(enriched["source"]) == {"timestral"}
    assert set(enriched["model_size"]) == {"209M"}
    assert all(enriched["issued_at"] == issued)
    validate_forecast_frame(enriched, len(core))


def test_enrich_frame_refuses_a_frame_missing_core_columns() -> None:
    broken = pd.DataFrame({"target_week": [], "p10": []})
    with pytest.raises(ValueError, match="missing columns"):
        enrich_frame(
            broken,
            product=FLOUR,
            variable=PRICE,
            issued_at=pd.Timestamp("2025-01-27 06:00", tz="UTC"),
            source="timestral",
        )


def test_enrich_frame_refuses_an_unknown_variable() -> None:
    core = pd.DataFrame(
        {
            "target_week": [pd.Timestamp("2025-02-03").date()],
            "p10": [1.0],
            "p50": [1.5],
            "p90": [2.0],
        }
    )
    with pytest.raises(ValueError, match="unknown variable"):
        enrich_frame(
            core,
            product=FLOUR,
            variable="not_a_variable",
            issued_at=pd.Timestamp("2025-01-27 06:00", tz="UTC"),
            source="timestral",
        )


def test_enrich_frame_keeps_its_band_invariant() -> None:
    """A crossed band must be rejected after enrichment, not silently kept."""
    core = pd.DataFrame(
        {
            "target_week": [pd.Timestamp("2025-02-03").date()],
            "p10": [3.0],  # above p50: wrong
            "p50": [1.5],
            "p90": [2.0],
        }
    )
    enriched = enrich_frame(
        core,
        product=FLOUR,
        variable=PRICE,
        issued_at=pd.Timestamp("2025-01-27 06:00", tz="UTC"),
        source="timestral",
    )
    with pytest.raises(ValueError, match="p10 <= p50 <= p90"):
        validate_forecast_frame(enriched, 1)
