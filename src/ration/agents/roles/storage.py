"""The storage round-1 agent."""

from ration.agents.roles._common import make_spec

SPEC = make_spec(
    "storage",
    """\
Your angle: stock against storage capacity.
Use days_of_cover to compare the (fictional) initial stock with weekly needs.
Use ingredient_need to see peaks that could exceed the (fictional) storage capacity.
Request the ingredient_kg series for ingredients with the tightest capacity or cover.
State clearly that stock and capacity are fictional figures, not measurements.
Tie every request reason to a measured cover or need figure.""",
    ("days_of_cover", "ingredient_need"),
)
