"""The staffing round-1 agent."""

from ration.agents.roles._common import make_spec

SPEC = make_spec(
    "staffing",
    """\
Your angle: fournil (bake) hours against the roster.
Use bake_hours for the weekly workload and bake_hours_vs_roster for the gap to capacity.
Use event_uplift to see how much events add to the workload.
Request the bake_hours series and the article_units series that drive peak workloads.
State clearly that the roster and bake minutes are fictional or assumed figures.
Tie every request reason to a measured hours figure or uplift.""",
    ("bake_hours", "bake_hours_vs_roster", "event_uplift"),
)
