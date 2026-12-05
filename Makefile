.PHONY: setup check test lint

setup:
	uv sync
	@test -f .env || (cp .env.exemple .env && echo "Created .env from .env.exemple: fill in the keys")

check:
	uv run python -m ration.services

test:
	uv run pytest

lint:
	uv run ruff check .
