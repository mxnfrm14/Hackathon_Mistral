PRODUCT ?= poultry
AS_OF ?= 2026-12-07

.PHONY: setup test agents-demo

setup:
	uv sync
	test -f .env || cp .env.exemple .env

test:
	uv run pytest -q

agents-demo:
	uv run python -m ration.agents.cli --product $(PRODUCT) --as-of $(AS_OF)
