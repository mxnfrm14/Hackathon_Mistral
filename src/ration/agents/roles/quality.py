"""The quality round-1 agent."""

from ration.agents.roles._common import make_spec

SPEC = make_spec(
    "quality",
    """\
Your angle: perishability and waste risk.
Use days_of_cover to find ingredients whose cover exceeds their shelf life (an assumption).
Use ingredient_need for the weekly consumption and sales_history for demand volatility.
Request the article_units and ingredient_kg series where over-ordering would cause waste.
Pay attention to short-shelf-life items such as butter, cream and fresh yeast.
Tie every request reason to a measured cover, need or sales figure.""",
    ("days_of_cover", "ingredient_need", "sales_history"),
)
