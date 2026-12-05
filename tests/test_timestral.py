"""Timestral client tests. Offline: the HTTP API is replaced by a fake transport that
records what was sent, so anti-leakage is checked on the actual payload."""

from __future__ import annotations

import json
import os

import httpx
import pandas as pd
import pytest

from ration.forecast.base import validate_forecast_frame
from ration.forecast.timestral import (
    TimestralError,
    TimestralForecastClient,
    forecast_series,
    weekly_values,
)

LEVELS = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
          0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]  # fmt: skip


def fake_api(sent: list[dict], status: int = 200) -> httpx.Client:
    """Answers like the real API: the quantile at level q is `last + 100 * q + step`."""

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
            200, json={"quantile_levels": LEVELS, "median": [median], "quantiles": [quantiles]}
        )

    return httpx.Client(transport=httpx.MockTransport(handler), base_url="http://fake")


def history(weeks: list[str], values: list[float], product: str = "flour") -> pd.DataFrame:
    week_start = pd.to_datetime(weeks).date
    return pd.DataFrame(
        {
            "product": product,
            "week_start": week_start,
            "issued_at": [pd.Timestamp(w, tz="UTC") + pd.Timedelta(hours=6) for w in weeks],
            "demand_kg": values,
            "price_eur": values,
        }
    )


def test_only_rows_issued_before_decision_are_sent():
    sent: list[dict] = []
    hist = history(["2025-01-06", "2025-01-13", "2025-01-20", "2025-01-27"], [10, 20, 30, 999])
    client = TimestralForecastClient(hist, http=fake_api(sent))

    client.forecast("flour", "demand_kg", pd.Timestamp("2025-01-20 06:00", tz="UTC"), 2)

    assert sent[0]["values"] == [10.0, 20.0, 30.0]  # 999 was issued after the decision
    assert 999 not in sent[0]["values"]


def test_forecast_maps_p10_p50_p90_and_target_weeks():
    hist = history(["2025-01-06", "2025-01-13", "2025-01-20"], [10, 20, 30])
    client = TimestralForecastClient(hist, http=fake_api([]))

    frame = client.forecast("flour", "demand_kg", pd.Timestamp("2025-02-01", tz="UTC"), 2)

    validate_forecast_frame(frame, 2)
    assert list(frame["target_week"].astype(str)) == ["2025-01-27", "2025-02-03"]
    assert frame["p10"].tolist() == pytest.approx([40.0, 41.0])
    assert frame["p50"].tolist() == pytest.approx([80.0, 81.0])
    assert frame["p90"].tolist() == pytest.approx([120.0, 121.0])


def test_missing_weeks_are_sent_as_null():
    hist = history(["2025-01-06", "2025-01-20", "2025-01-27"], [10, 30, 40])
    rows = hist.rename(columns={"demand_kg": "value"})
    assert weekly_values(rows) == [10.0, None, 30.0, 40.0]


def test_api_error_is_raised_with_status():
    with pytest.raises(TimestralError, match="HTTP 500"):
        forecast_series([1.0, 2.0, 3.0], 2, http=fake_api([], status=500))


def test_too_short_series_is_rejected_before_calling():
    with pytest.raises(ValueError, match="at least 2"):
        forecast_series([1.0], 2, http=fake_api([]))


@pytest.mark.skipif(os.environ.get("RUN_INTEGRATION") != "1", reason="set RUN_INTEGRATION=1")
def test_live_api_returns_ordered_quantiles():
    result = forecast_series([300, 320, 310, 330, 340, 335, 350, 360], 4)
    p10, p50, p90 = result.quantile(0.1), result.quantile(0.5), result.quantile(0.9)
    assert len(p50) == 4
    assert all(a <= b <= c for a, b, c in zip(p10, p50, p90, strict=True))


def test_resolve_base_url_falls_back_to_next_candidate(monkeypatch):
    from ration.forecast import timestral

    def fake_get(url, timeout):
        if url.startswith("http://localhost"):
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={"status": "ok"})

    monkeypatch.setattr(timestral.httpx, "get", fake_get)
    url = timestral.resolve_base_url(("http://localhost:8000", "https://public.example/"))
    assert url == "https://public.example"


def test_resolve_base_url_raises_when_none_reachable(monkeypatch):
    from ration.forecast import timestral

    def refuse(url, timeout):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(timestral.httpx, "get", refuse)
    with pytest.raises(TimestralError, match="no Timestral API reachable"):
        timestral.resolve_base_url(("http://localhost:8000",))
