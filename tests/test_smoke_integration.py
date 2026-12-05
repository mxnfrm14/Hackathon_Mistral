"""Live end-to-end test (network, costs a few tokens). Run with RUN_INTEGRATION=1."""

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_INTEGRATION") != "1", reason="set RUN_INTEGRATION=1 to hit real services"
)


def test_smoke_pipeline_end_to_end():
    from ration import smoke

    result = smoke.run()
    assert result["rows_read"] == 7  # the row issued after as_of was filtered out
    assert result["answer"]
    assert result["stored"]
    assert result["trace_url"]
