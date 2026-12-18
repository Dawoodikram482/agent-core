"""Call an agent over HTTP: what a supervisor uses to discover and run sub-agents."""

from types import TracebackType
from typing import Any, Self

import httpx
from pydantic import BaseModel, ValidationError

from agent_core.contract.models import CARD_PATH, RUN_PATH, AgentCard, RunRequest, RunResult


class AgentClientError(RuntimeError):
    """The agent could not be reached, or did not answer with the contract's JSON."""


class AgentClient:
    """A client for one agent's contract endpoints.

    Failed runs come back as RunResult with ``status="failed"``, not as exceptions; only
    transport problems and non-contract answers raise :class:`AgentClientError`.

    Example:
        async with AgentClient("http://127.0.0.1:8000") as pitwall:
            card = await pitwall.card()
            result = await pitwall.run(RunRequest(skill="strategy.ask", input="Who won Monza?"))
    """

    def __init__(
        self, base_url: str, *, timeout_s: float = 120.0, http: httpx.AsyncClient | None = None
    ) -> None:
        self._owned = http is None
        self._http = http or httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout_s)

    async def card(self) -> AgentCard:
        """The agent's card."""
        response = await self._send("GET", CARD_PATH)
        return self._parse(AgentCard, response)

    async def run(self, request: RunRequest) -> RunResult:
        """Run a task and return the agent's result, failed ones included."""
        response = await self._send("POST", RUN_PATH, json=request.model_dump(mode="json"))
        return self._parse(RunResult, response)

    async def aclose(self) -> None:
        """Close the HTTP client, if this object created it."""
        if self._owned:
            await self._http.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self.aclose()

    async def _send(self, method: str, path: str, json: dict[str, Any] | None = None) -> httpx.Response:
        try:
            return await self._http.request(method, path, json=json)
        except httpx.HTTPError as error:
            raise AgentClientError(f"{method} {path} failed: {error}") from error

    @staticmethod
    def _parse[T: BaseModel](model: type[T], response: httpx.Response) -> T:
        try:
            return model.model_validate_json(response.content)
        except ValidationError as error:
            where = f"{response.request.url} answered HTTP {response.status_code}"
            message = f"{where} without a valid {model.__name__}: {response.text[:200]}"
            raise AgentClientError(message) from error
