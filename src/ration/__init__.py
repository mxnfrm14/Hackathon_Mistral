"""RATION backtest engine.

Offline-only purchasing engine: synthetic data, stub strategies, no network,
no LLM, no database. Every external dependency sits behind an interface so the
real implementations can replace the stubs without touching the engine.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
