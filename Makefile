.PHONY: setup check test lint smoke test-live

setup:
	uv sync
	@test -f .env || (cp .env.exemple .env && echo "Created .env from .env.exemple: fill in the keys")

check:
	uv run python -m ration.services

test:
	uv run pytest

lint:
	uv run ruff check .

smoke:
	uv run python -m ration.smoke

test-live:
	RUN_INTEGRATION=1 uv run pytest -v tests/test_smoke_integration.py
