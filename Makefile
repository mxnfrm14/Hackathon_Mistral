# RATION. The backtest engine targets (synth, test, backtest) run offline on
# synthetic data. The service targets (check, smoke, test-live) call ClickHouse,
# Mistral and Langfuse and need a filled-in .env.
#
# Commands go through uv, per CLAUDE.md: `uv run <cmd>` syncs the project
# environment from pyproject.toml + uv.lock before executing. Point UV at a
# different binary with `make test UV=/path/to/uv`.
UV ?= uv
RUN := $(UV) run

# The package is installed by `uv sync`, but keeping src/ on the path makes the
# targets work against a checkout that has not been synced yet.
export PYTHONPATH := src

.DEFAULT_GOAL := help
.PHONY: help setup synth forecast test lint backtest check smoke agents agents-fixture test-live ingest-sales ingest-extra build-app-sales round1 clean

help:
	@echo "make setup      install dependencies with uv and create .env from the template"
	@echo "make synth      generate the synthetic market into data/synth/"
	@echo "make forecast   score every model on validation and write reports/forecast_quality.md"
	@echo "make test       run the test suite (no network, no API keys needed)"
	@echo "make lint       run ruff"
	@echo "make backtest   run the validation slice and write reports/backtest.md"
	@echo "make check      check that ClickHouse, Langfuse and Mistral answer"
	@echo "make smoke      run one traced agent through all services (synthetic data)"
	@echo "make agents     round 2 on real data: agents evaluate the forecasts stored by round 1, planner recommends (RUN_ID=..., costs tokens)"
	@echo "make agents-fixture  round 2 on the SYNTHETIC fixture, forecast live (AS_OF=YYYY-MM-DD, costs tokens)"
	@echo "make test-live  run the live end-to-end test (costs a few tokens)"
	@echo "make ingest-sales  load the real Kaggle bakery sales into ClickHouse"
	@echo "make ingest-extra  load the extra sales datasets (ddop, Bread Basket, Favorita)"
	@echo "make build-app-sales  build the app sales table (real + SIMULATED days and events)"
	@echo "make round1   run round 1: agents plan, Timestral forecasts (AS_OF=YYYY-MM-DD optional)"
	@echo "make clean      remove generated data, figures and caches"

setup:
	$(UV) sync
	@test -f .env || (cp .env.exemple .env && echo "Created .env from .env.exemple: fill in the keys")

synth:
	$(RUN) python -m ration.synth.generate_market

forecast:
	$(RUN) python -m ration.forecast.report

test:
	$(RUN) pytest

lint:
	$(RUN) ruff check .

backtest:
	$(RUN) python -m ration.backtest.report

check:
	$(RUN) python -m ration.services

smoke:
	$(RUN) python -m ration.smoke

# Round 2 on the real bakery: reads the forecasts round 1 stored (RUN_ID, default the latest
# run, not after AS_OF when given). Run `make round1` first.
agents:
	$(RUN) python -m ration.agents.round2 --round1 $(or $(RUN_ID),latest) $(if $(AS_OF),--as-of $(AS_OF)) --clickhouse

# Round 2 on the SYNTHETIC fixture, forecast live by Timestral (plumbing check, no round 1).
# The default date belongs to this target only: a global `AS_OF ?=` would also pin `make round1`.
agents-fixture:
	$(RUN) python -m ration.agents.round2 --as-of $(or $(AS_OF),2021-12-13) --clickhouse $(if $(PROVIDER),--provider $(PROVIDER))

test-live:
	RUN_INTEGRATION=1 $(RUN) pytest -v tests/test_smoke_integration.py

ingest-sales:
	$(RUN) python -m ration.ingest.bakery_sales

ingest-extra:
	$(RUN) python -m ration.ingest.ddop_bakery
	$(RUN) python -m ration.ingest.bread_basket
	$(RUN) python -m ration.ingest.favorita

build-app-sales:
	$(RUN) python -m ration.synth.app_sales

round1:
	$(RUN) python -m ration.agents.round1 $(if $(AS_OF),--as-of $(AS_OF))

clean:
	rm -rf data/synth reports/figures
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache
