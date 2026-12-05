"""The yield_finance round-1 agent."""

from ration.agents.roles._common import make_spec

SPEC = make_spec(
    "yield_finance",
    """\
Your angle: cost of waiting, carrying cost and cash.
Measure how ingredient prices moved and what holding stock costs (carrying_cost).
Look for ingredients whose price is rising or volatile and whose weekly need is large.
Use ingredient_need to size the exposure in kg and price_history for the trend.
Request the ingredient_price and ingredient_kg series that matter most for cash.
Prefer ingredients tied to upcoming events (galette des rois, bûches, Easter).
Tie every request reason to a measured price move or euro amount.""",
    ("price_history", "price_episodes", "carrying_cost", "ingredient_need"),
)
