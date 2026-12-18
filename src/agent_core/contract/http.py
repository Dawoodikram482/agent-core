"""The contract over HTTP, as a FastAPI router (needs the ``http`` extra).

::

    GET  /.well-known/agent-card.json   the AgentCard, with this service's URL filled in
    POST /v1/run                        RunRequest -> RunResult

Every response to ``/v1/run`` is a RunResult, failures included, so a caller always gets
a request id, a status and an error code. The HTTP status mirrors it: 200 completed, 404
unknown skill, 422 a failure the agent reported (or invalid JSON), 503 a retryable
failure, 500 a crash.
"""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from agent_core.contract.agent import Agent
from agent_core.contract.models import CARD_PATH, RUN_PATH, AgentCard, RunRequest, RunResult
from agent_core.contract.runner import execute


def contract_router(agent: Agent, *, public_url: str | None = None) -> APIRouter:
    """Routes for ``agent``'s card and run API.

    Args:
        agent: The agent to serve.
        public_url: The URL callers use, when it differs from what the request shows
            (behind a proxy or on Cloud Run). By default it comes from the request.
    """
    router = APIRouter(tags=["agent contract"])

    @router.get(CARD_PATH, response_model=AgentCard, response_model_by_alias=True)
    def card(request: Request) -> AgentCard:
        """The agent's card: who it is, its skills, where to call it."""
        return agent.card().at(public_url or str(request.base_url))

    @router.post(
        RUN_PATH, response_model=RunResult, responses={404: {"model": RunResult}, 503: {"model": RunResult}}
    )
    async def run(body: RunRequest) -> JSONResponse:
        """Run a task; the body is always a RunResult."""
        result, status = await execute(agent, body)
        return JSONResponse(result.model_dump(mode="json"), status_code=status)

    return router
