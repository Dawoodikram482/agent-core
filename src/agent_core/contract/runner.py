"""Run a request against an agent, the same way for every transport.

:func:`execute` checks the skill, binds the request id as the correlation id (so logs and
traces of the run carry it), times the run and turns exceptions into failed results. The
HTTP router uses it, and a supervisor calling a sub-agent in the same process can too.
"""

import time

from agent_core.contract.agent import Agent, AgentError
from agent_core.contract.models import RunRequest, RunResult
from agent_core.observability import correlation_scope, get_logger

log = get_logger(__name__)


async def execute(agent: Agent, request: RunRequest) -> tuple[RunResult, int]:
    """Run ``request`` on ``agent``; returns the result and the HTTP status that fits it.

    Never raises for the agent's own failures: an unknown skill is 404, an
    :class:`AgentError` its ``status_code``, any other exception 500 with code ``internal``
    (its message is logged, not returned, so internals do not leak to callers).
    """
    card = agent.card()
    started = time.perf_counter()
    with correlation_scope(request.request_id):
        if card.skill(request.skill) is None:
            known = ", ".join(s.id for s in card.skills)
            result, status = (
                RunResult.failed(request, "unknown_skill", f"No skill {request.skill!r}; try: {known}"),
                404,
            )
        else:
            log.info("agent run started", skill=request.skill, parent_request_id=request.parent_request_id)
            try:
                result, status = await agent.run(request), 200
            except AgentError as error:
                result = RunResult.failed(request, error.code, error.message, retryable=error.retryable)
                status = error.status_code
            except Exception:
                log.exception("agent run crashed", skill=request.skill)
                result, status = RunResult.failed(request, "internal", "The agent failed unexpectedly."), 500
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        result = result.model_copy(
            update={
                "agent": f"{card.name}/{card.version}",
                "duration_ms": elapsed_ms,
                "request_id": request.request_id,
            }
        )
        if result.status == "failed" and status == 200:
            status = 503 if result.error is not None and result.error.retryable else 422
        log.info("agent run finished", skill=request.skill, status=result.status, duration_ms=elapsed_ms)
    return result, status
