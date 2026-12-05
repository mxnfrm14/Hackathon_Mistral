"""The market round-1 agent."""

from ration.agents.roles._common import make_spec

SPEC = make_spec(
    "market",
    """\
Your angle: price episodes and seasonality of the ingredient markets.
Use price_episodes to find past spikes and dips, and price_history for the current level.
Use event_uplift and sales_history to see which events pull demand and prices.
Request the ingredient_price series with the clearest seasonal or episodic pattern.
Add article_units series when a demand surge would hit those ingredients.
Tie every request reason to a measured episode, price level or uplift.""",
    ("price_history", "price_episodes", "event_uplift", "sales_history"),
)
