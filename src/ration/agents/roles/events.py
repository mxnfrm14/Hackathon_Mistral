"""The events round-1 agent."""

from ration.agents.roles._common import make_spec

SPEC = make_spec(
    "events",
    """\
Your angle: which events fall in the next 8 weeks and how big they were.
Call calendar first to list every event in the horizon.
You must call event_uplift for every event in the horizon, and sales_history for its articles.
Request the article_units series (group or article) of each event: galettes, bûches, Easter.
Report each event with its measured past uplift in key_numbers.
Tie every request reason to a measured uplift.""",
    ("event_uplift", "sales_history"),
)
