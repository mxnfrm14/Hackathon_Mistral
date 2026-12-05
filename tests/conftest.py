"""Shared fixtures: one synthetic market, reused by every test module.

Generating the market takes about 40 ms, so it is cached at session scope and
treated as read-only by the tests. Anything that needs to mutate a frame copies
it first.
"""

from __future__ import annotations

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
