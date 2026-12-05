"""Offline tests for the service layer (no network)."""

import pytest

from ration import config, db, llm


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for var in (
        "MISTRAL_API_KEY",
        "MISTRAL_PRICE_INPUT_PER_MTOK",
        "MISTRAL_PRICE_OUTPUT_PER_MTOK",
        "CLICKHOUSE_HOST",
        "CLICKHOUSE_PASSWORD",
        "CLICKHOUSE_DATABASE",
    ):
        monkeypatch.delenv(var, raising=False)
    # Point .env loading at an empty folder so the real .env is not read.
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    config.get_settings.cache_clear()
    db.get_clickhouse.cache_clear()
    yield monkeypatch
    config.get_settings.cache_clear()
    db.get_clickhouse.cache_clear()


def test_missing_clickhouse_settings_name_the_variables(clean_env):
    with pytest.raises(config.MissingSettingError, match="CLICKHOUSE_HOST"):
        db.get_clickhouse()


def test_invalid_database_name_is_rejected(clean_env):
    clean_env.setenv("CLICKHOUSE_DATABASE", "ration; DROP TABLE x")
    with pytest.raises(ValueError, match="Invalid CLICKHOUSE_DATABASE"):
        db.get_clickhouse()


def test_compute_cost_none_when_prices_unset(clean_env):
    assert llm.compute_cost(1000, 500, config.get_settings()) is None


def test_compute_cost_from_prices(clean_env):
    clean_env.setenv("MISTRAL_PRICE_INPUT_PER_MTOK", "2")
    clean_env.setenv("MISTRAL_PRICE_OUTPUT_PER_MTOK", "6")
    cost = llm.compute_cost(1_000_000, 500_000, config.get_settings())
    assert cost == {"input": 2.0, "output": 3.0, "total": 5.0}


def test_run_sql_file_splits_statements(monkeypatch, tmp_path):
    sql = tmp_path / "schema.sql"
    sql.write_text(
        "-- comment; not a statement\nCREATE TABLE a (x Int8) ENGINE = Memory;\n\nSELECT 1;\n"
    )
    seen = []
    monkeypatch.setattr(db, "command", lambda stmt, parameters=None: seen.append(stmt))
    assert db.run_sql_file(sql) == 2
    assert seen == ["CREATE TABLE a (x Int8) ENGINE = Memory", "SELECT 1"]


def test_compute_cost_none_for_other_model(clean_env):
    clean_env.setenv("MISTRAL_PRICE_INPUT_PER_MTOK", "2")
    clean_env.setenv("MISTRAL_PRICE_OUTPUT_PER_MTOK", "6")
    assert llm.compute_cost(1000, 500, config.get_settings(), "mistral-small-latest") is None


def test_text_skips_reasoning_chunks():
    from types import SimpleNamespace as NS

    chunks = [
        NS(type="thinking", thinking=[]),
        NS(type="text", text="Sales "),
        NS(type="text", text="rise."),
    ]
    response = NS(choices=[NS(message=NS(content=chunks))])
    assert llm.text(response) == "Sales rise."
    assert llm.text(NS(choices=[NS(message=NS(content="plain"))])) == "plain"
