"""End-to-end smoke test through every service. Run with `make smoke`.

One Langfuse trace covers: ClickHouse write -> anti-leakage read -> Mistral call ->
ClickHouse write of the agent output. All data is SYNTHETIC.
"""

from __future__ import annotations

import sys
import uuid
from datetime import UTC, datetime, timedelta

import pandas as pd

from ration import db, llm
from ration.observability.tracing import agent_trace, current_trace_id, flush, trace_url

SMOKE_MODEL = "mistral-small-latest"  # cheapest model, enough for a connectivity test


def _synthetic_sales(run_id: str, as_of: datetime) -> pd.DataFrame:
    """7 days known at `as_of`, plus 1 row issued after it that must never be read."""
    rows = [
        {
            "run_id": run_id,
            "day": (as_of - timedelta(days=7 - i)).date(),
            "issued_at": as_of - timedelta(days=7 - i, hours=-20),
            "product": "baguette",
            "units": 300 + 10 * i,
            "source": "synthetic",
        }
        for i in range(7)
    ]
    rows.append(
        {
            **rows[-1],
            "day": as_of.date() + timedelta(days=1),
            "issued_at": as_of + timedelta(days=1),
            "units": 999_999,
        }
    )  # future: leak bait
    return pd.DataFrame(rows)


def run(as_of: datetime | None = None) -> dict:
    as_of = as_of or datetime(2025, 12, 1, tzinfo=UTC)
    run_id = uuid.uuid4().hex[:12]
    db.run_sql_file("sql/000_smoke.sql")

    with agent_trace(
        "smoke_agent",
        session_id=f"smoke-{run_id}",
        tags=["smoke"],
        input={"as_of": as_of.isoformat()},
        metadata={"run_id": run_id},
    ) as root:
        db.insert_df("smoke_sales", _synthetic_sales(run_id, as_of))

        sales = db.query_rows(
            "SELECT day, units FROM smoke_sales"
            " WHERE run_id = {run_id:String} AND issued_at <= {as_of:DateTime('UTC')}"
            " ORDER BY day",
            {"run_id": run_id, "as_of": as_of},
        )
        if any(r["units"] == 999_999 for r in sales):
            raise AssertionError("Anti-leakage violated: a row issued after as_of was read")

        history = ", ".join(f"{r['day']}: {r['units']}" for r in sales)
        response = llm.chat(
            [
                {"role": "system", "content": "You are a bakery analyst. Answer in one sentence."},
                {
                    "role": "user",
                    "content": f"Daily baguette sales (synthetic): {history}. What is the trend?",
                },
            ],
            name="smoke_agent.chat",
            model=SMOKE_MODEL,
            max_tokens=60,
            temperature=0,
        )
        answer = response.choices[0].message.content
        trace_id = current_trace_id() or ""

        db.insert_df(
            "smoke_agent_outputs",
            pd.DataFrame(
                [
                    {
                        "run_id": run_id,
                        "created_at": datetime.now(UTC),
                        "as_of": as_of,
                        "agent": "smoke_agent",
                        "model": SMOKE_MODEL,
                        "output": answer,
                        "prompt_tokens": response.usage.prompt_tokens or 0,
                        "completion_tokens": response.usage.completion_tokens or 0,
                        "trace_id": trace_id,
                    }
                ]
            ),
        )
        stored = db.query_rows(
            "SELECT output FROM smoke_agent_outputs WHERE run_id = {run_id:String}",
            {"run_id": run_id},
        )
        root.update(output={"answer": answer, "rows_read": len(sales)})
        url = trace_url(trace_id)

    flush()
    return {
        "run_id": run_id,
        "rows_read": len(sales),
        "answer": answer,
        "stored": len(stored) == 1,
        "trace_url": url,
    }


def main() -> int:
    result = run()
    for key, value in result.items():
        print(f"{key}: {value}")
    return 0 if result["stored"] and result["rows_read"] == 7 else 1


if __name__ == "__main__":
    sys.exit(main())
