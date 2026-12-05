"""The RATION agents: five auditors and the contrarian."""

from . import (
    contrarian_agent,
    market_agent,
    quality_agent,
    staffing_agent,
    storage_agent,
    yield_agent,
)

AUDITOR_SPECS = {
    "yield": yield_agent.SPEC,
    "market": market_agent.SPEC,
    "quality": quality_agent.SPEC,
    "storage": storage_agent.SPEC,
    "staffing": staffing_agent.SPEC,
}
CONTRARIAN_SPEC = contrarian_agent.SPEC

__all__ = ["AUDITOR_SPECS", "CONTRARIAN_SPEC"]
