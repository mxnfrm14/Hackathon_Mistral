"""The six round-1 agents."""

from ration.agents.roles import events, market, quality, staffing, storage, yield_finance
from ration.agents.roles._common import ROUND1_RULES
from ration.agents.runner import AgentSpec

ROUND1_SPECS: dict[str, AgentSpec] = {
    m.SPEC.name: m.SPEC for m in (yield_finance, market, quality, storage, staffing, events)
}

__all__ = ["ROUND1_RULES", "ROUND1_SPECS"]
