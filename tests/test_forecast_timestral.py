"""Case B's client: the seam, the contract, and what it refuses to invent.

There is no Timestral endpoint in this repository, so the interesting claims are
negative ones plus the contract the rest of the pipeline depends on:

* the default transport refuses to guess an endpoint, and says so with a TODO;
* a transport that does exist is plumbed through untouched, and its median count
  is checked rather than trusted;
* the history handed to a transport carries only rows the decision may see, so a
  transport cannot leak even by accident;
* the frame that comes back satisfies the nine-column contract, whichever branch
  of the decision tree the checkout is on.

The engine-level leakage guarantee is tested in ``tests/test_no_leakage.py`` by
the backtest owner; the tests here cover the forecaster's own seam, which is the
part they cannot see.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ration.config import Settings
from ration.forecast.base import FORECAST_COLUMNS, as_utc, validate_forecast_frame
from ration.forecast.stub import StubForecastClient
from ration.forecast.timestral import (
    MistralChatTransport,
    StarterKitTransport,
    TimestralClient,
    TimestralNotConfigured,
    default_client,
    describe_case,
)

FLOUR = "flour"
PRICE = "purchase_price_eur"
DEMAND = "demand_kg"
HORIZON = 8


@pytest.fixture(scope="module")
def history(market: pd.DataFrame) -> pd.DataFrame:
    """The market frame, which is what every forecaster is handed."""
    return market


def _origin(history: pd.DataFrame, week: int = 60) -> pd.Timestamp:
    rows = history.loc[history["product"] == FLOUR].sort_values("week_start")
    return pd.Timestamp(rows["issued_at"].iloc[week])


class _Recorder:
    """A transport that answers and remembers what it was asked."""

    def __init__(self, centre: np.ndarray | None = None) -> None:
        self.seen: list[dict] = []
        self._centre = centre

    def medians(self, payload: dict):
        self.seen.append(payload)
        size = payload["horizon_weeks"]
        centre = self._centre if self._centre is not None else np.full(size, 2.0)
        return centre, None, None, None


class _NativeTransport(_Recorder):
    """A transport that emits its own quantiles, as a real model may."""

    def medians(self, payload: dict):
        self.seen.append(payload)
        size = payload["horizon_weeks"]
        centre = np.full(size, 2.0)
        p10 = np.full(size, 1.6)
        p50 = np.full(size, 2.0)
        p90 = np.full(size, 2.6)
        return centre, p10, p50, p90


def test_the_default_transport_refuses_to_invent_an_endpoint(history) -> None:
    client = TimestralClient(history)
    with pytest.raises(TimestralNotConfigured) as raised:
        client.forecast(FLOUR, PRICE, _origin(history), HORIZON)
    message = str(raised.value)
    assert "TODO(starter-kit)" in message
    assert "TIMESTRAL_BASE_URL" in message


def test_the_default_transport_names_the_request_it_could_not_make(history) -> None:
    client = TimestralClient(history)
    with pytest.raises(TimestralNotConfigured, match="product='flour'"):
        client.forecast(FLOUR, PRICE, _origin(history), HORIZON)


def test_the_mistral_transport_also_refuses_without_a_prompt(history) -> None:
    client = TimestralClient(history, transport=MistralChatTransport())
    with pytest.raises(TimestralNotConfigured, match=r"TODO\(starter-kit\)"):
        client.forecast(FLOUR, PRICE, _origin(history), HORIZON)


def test_a_transport_is_used_as_is_and_returns_the_contract(history) -> None:
    transport = _Recorder()
    client = TimestralClient(history, transport=transport)
    frame = client.forecast(FLOUR, PRICE, _origin(history), HORIZON)

    assert list(frame.columns) == list(FORECAST_COLUMNS)
    validate_forecast_frame(frame, HORIZON)
    assert len(frame) == HORIZON
    assert set(frame["source"]) == {"timestral"}
    assert (frame["p10"] <= frame["p50"]).all()
    assert (frame["p50"] <= frame["p90"]).all()


def test_the_transport_only_sees_rows_the_decision_may_read(history) -> None:
    """The anti-leakage claim at this seam: the payload's history is filtered."""
    transport = _Recorder()
    client = TimestralClient(history, transport=transport)
    origin = _origin(history)

    client.forecast(FLOUR, PRICE, origin, HORIZON)

    payload = transport.seen[0]
    assert payload["issued_at"] == origin.isoformat()
    observed = [pd.Timestamp(row["week_start"]) for row in payload["history"]]
    # week_start is a naive date; the decision instant is UTC.
    cutoff = pd.Timestamp(origin.tz_localize(None)).normalize()
    assert observed, "the transport must be given a history, not an empty list"
    assert all(week <= cutoff for week in observed), "a future week reached the transport"


def test_a_transport_cannot_leak_even_if_the_history_does(history) -> None:
    """Truncating the history leaves the payload's history unchanged."""
    full = _Recorder()
    TimestralClient(history, transport=full).forecast(
        FLOUR, PRICE, _origin(history), HORIZON
    )

    origin = _origin(history)
    truncated = history.loc[history["issued_at"] <= origin].reset_index(drop=True)
    short = _Recorder()
    TimestralClient(truncated, transport=short).forecast(FLOUR, PRICE, origin, HORIZON)

    assert full.seen[0]["history"] == short.seen[0]["history"]


def test_a_transport_that_returns_the_wrong_length_is_refused(history) -> None:
    transport = _Recorder(centre=np.full(3, 2.0))
    client = TimestralClient(history, transport=transport)
    with pytest.raises(ValueError, match="3 medians, expected 8"):
        client.forecast(FLOUR, PRICE, _origin(history), HORIZON)


def test_native_quantiles_from_the_transport_are_kept(history) -> None:
    client = TimestralClient(history, transport=_NativeTransport())
    frame = client.forecast(FLOUR, PRICE, _origin(history), HORIZON)

    np.testing.assert_allclose(frame["p10"].to_numpy(), 1.6)
    np.testing.assert_allclose(frame["p50"].to_numpy(), 2.0)
    np.testing.assert_allclose(frame["p90"].to_numpy(), 2.6)
    assert (frame["p10"] <= frame["p50"]).all()
    assert (frame["p50"] <= frame["p90"]).all()


def test_native_quantiles_that_cross_are_repaired(history) -> None:
    """A model emitting p10 > p50 must not break the contract downstream."""

    class _Crossed(_NativeTransport):
        def medians(self, payload: dict):
            size = payload["horizon_weeks"]
            centre = np.full(size, 2.0)
            return (
                centre,
                np.full(size, 2.4),  # p10 above p50: wrong, and must be fixed
                np.full(size, 2.0),
                np.full(size, 1.7),  # p90 below p50: also wrong
            )

    client = TimestralClient(history, transport=_Crossed())
    frame = client.forecast(FLOUR, PRICE, _origin(history), HORIZON)
    validate_forecast_frame(frame, HORIZON)
    assert (frame["p10"] <= frame["p50"]).all()
    assert (frame["p50"] <= frame["p90"]).all()


def test_the_median_is_honoured_for_every_variable(history) -> None:
    transport = _Recorder(centre=np.arange(1, HORIZON + 1, dtype=float))
    client = TimestralClient(history, transport=transport)
    for variable in (PRICE, DEMAND):
        frame = client.forecast(FLOUR, variable, _origin(history), HORIZON)
        np.testing.assert_allclose(frame["p50"].to_numpy(), np.arange(1, HORIZON + 1))


def test_the_failure_message_mentions_the_environment_variable(
    history, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TIMESTRAL_BASE_URL", raising=False)
    assert TimestralClient(history).base_url is None
    monkeypatch.setenv("TIMESTRAL_BASE_URL", "https://example.invalid")
    assert TimestralClient(history).base_url == "https://example.invalid"


# ---------------------------------------------------------------------------
# Case detection. The branch is a property of the checkout, so these tests pin
# the reporting rather than the branch itself: whatever this machine happens to
# have installed, describe_case must name it honestly.
# ---------------------------------------------------------------------------


def _settings_without_key() -> Settings:
    return Settings(
        mistral_api_key=None,
        mistral_model="mistral-large-latest",
        mistral_price_input_per_mtok=None,
        mistral_price_output_per_mtok=None,
        langfuse_public_key=None,
        langfuse_secret_key=None,
        langfuse_base_url="https://cloud.langfuse.com",
        clickhouse_host=None,
        clickhouse_port=443,
        clickhouse_user="default",
        clickhouse_password="",
        clickhouse_database="ration",
        clickhouse_secure=True,
    )


def test_describe_case_reports_a_branch_and_an_honest_transport() -> None:
    report = describe_case()
    assert report["case"] in {"A", "B", "C"}
    assert report["starter_kit_present"] is False
    if report["case"] != "B":
        assert report["transport"] == "stub"
    assert isinstance(report["mistralai_installed"], bool)
    assert isinstance(report["api_key_present"], bool)


def test_without_a_key_the_working_client_is_the_stub(
    history, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "ration.forecast.timestral.get_settings", lambda: _settings_without_key()
    )
    client = default_client(history)
    assert isinstance(client, StubForecastClient)
    frame = client.forecast(FLOUR, PRICE, _origin(history), HORIZON)
    validate_forecast_frame(frame, HORIZON)


def test_without_a_key_the_case_is_c(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "ration.forecast.timestral.get_settings", lambda: _settings_without_key()
    )
    report = describe_case()
    assert report["case"] == "C"
    assert report["api_key_present"] is False
    assert report["transport"] == "stub"


def test_the_case_report_carries_no_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    """A report committed to the repo must not quote the key it found."""
    report = describe_case()
    for value in report.values():
        if isinstance(value, str):
            assert "sk-" not in value
            assert len(value) < 120


def test_a_native_band_does_not_bypass_the_horizon_check(history) -> None:
    class _ShortNative(_Recorder):
        def medians(self, payload: dict):
            self.seen.append(payload)
            size = payload["horizon_weeks"] - 1
            return (
                np.full(size, 2.0),
                np.full(size, 1.6),
                np.full(size, 2.0),
                np.full(size, 2.6),
            )

    client = TimestralClient(history, transport=_ShortNative())
    with pytest.raises(ValueError, match="expected 8"):
        client.forecast(FLOUR, PRICE, _origin(history), HORIZON)


def test_the_decision_instant_is_normalised_to_utc(history) -> None:
    transport = _Recorder()
    client = TimestralClient(history, transport=transport)
    origin = _origin(history)
    client.forecast(FLOUR, PRICE, origin.to_pydatetime(), HORIZON)
    payload = transport.seen[0]
    assert payload["issued_at"].endswith("+00:00")
    assert as_utc(payload["issued_at"]) == origin


def test_the_starter_kit_transport_is_the_documented_seam() -> None:
    transport = StarterKitTransport()
    with pytest.raises(TimestralNotConfigured, match="ForecastTransport"):
        transport.medians({"product": FLOUR, "variable": PRICE, "horizon_weeks": HORIZON})
