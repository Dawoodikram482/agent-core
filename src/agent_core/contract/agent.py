"""The contract every agent implements: a card, and ``run``."""

from typing import Protocol, runtime_checkable

from agent_core.contract.models import AgentCard, RunRequest, RunResult


@runtime_checkable
class Agent(Protocol):
    """An agent a supervisor can discover and call.

    Implementations return a :class:`RunResult` for every request they understand, failed
    ones included (``RunResult.failed``). Raising :class:`AgentError` is the same as
    returning a failed result; any other exception is reported as an ``internal`` error.
    """

    def card(self) -> AgentCard:
        """What the agent offers. Must not do I/O: it is served on every discovery request."""
        ...

    async def run(self, request: RunRequest) -> RunResult:
        """Do the task. ``request.skill`` is already checked against the card."""
        ...


class AgentError(Exception):
    """A failure the agent can name: reported as a failed RunResult with this code.

    Args:
        code: Stable reason, e.g. ``llm_unavailable``, ``invalid_input``.
        message: For humans.
        retryable: True when the same request may succeed later.
        status_code: HTTP status for the HTTP binding (503 for retryable, 400 for bad input...).
    """

    def __init__(
        self, code: str, message: str, *, retryable: bool = False, status_code: int | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.status_code = status_code or (503 if retryable else 500)
