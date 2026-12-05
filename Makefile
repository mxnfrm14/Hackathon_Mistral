# Backtest engine for RATION. Everything here runs offline on synthetic data.
#
# PYTHON is the interpreter used for every target. Override it if your default
# `python3` is older than 3.11:
#     make test PYTHON=/opt/anaconda3/bin/python
PYTHON ?= python3
export PYTHONPATH := src

.DEFAULT_GOAL := help
.PHONY: help synth test backtest clean

help:
	@echo "make synth     generate the synthetic market into data/synth/"
	@echo "make test      run the test suite (no network, no API keys needed)"
	@echo "make backtest  run the validation slice and write reports/backtest.md"
	@echo "make clean     remove generated data, figures and caches"

synth:
	$(PYTHON) -m ration.synth.generate_market

test:
	$(PYTHON) -m pytest

backtest:
	$(PYTHON) -m ration.backtest.report

clean:
	rm -rf data/synth reports/figures
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache
