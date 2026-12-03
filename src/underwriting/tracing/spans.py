"""The agent span: the record the course trace format is built from.

Node adapters (``graph/nodes.py``) wrap each agent call in ``agent_span``. Its input is the state
slice the agent read, its output the typed result it wrote, and ``case_id`` rides along as
metadata that every child span (attempts, LLM calls, lookups) inherits.
"""

from collections.abc import Callable
from typing import cast

from langsmith import traceable


def agent_span[**P, R](name: str, *, case_id: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorate(fn: Callable[P, R]) -> Callable[P, R]:
        traced = traceable(name=name, run_type="chain", metadata={"case_id": case_id})(fn)
        # The wrapper also accepts langsmith_extra=; callers only ever use fn's own signature.
        return cast(Callable[P, R], traced)

    return decorate
