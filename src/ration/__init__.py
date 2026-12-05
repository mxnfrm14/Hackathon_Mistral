"""RATION: forecast, then prescribe.

Two layers:

- the backtest engine (``synth``, ``forecast``, ``backtest``): offline-only, synthetic
  data, no network, no LLM, no database. Every external dependency sits behind an
  interface so real implementations can replace the stubs without touching the engine;
- the service layer (``config.Settings``, ``db``, ``llm``, ``observability``): shared
  ClickHouse, Mistral and Langfuse access for the agents and the pipeline.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
