"""The agent contract: every Agent Avenger agent serves a card and a run API.

A supervisor discovers an agent by reading its :class:`AgentCard` and calls it with a
:class:`RunRequest`; the agent answers with a :class:`RunResult`. Over HTTP that is
``GET /.well-known/agent-card.json`` and ``POST /v1/run`` (:func:`contract_router`, in the
``http`` extra); in one process, :func:`execute`.
"""

from agent_core.contract.agent import Agent, AgentError
from agent_core.contract.client import AgentClient, AgentClientError
from agent_core.contract.models import (
    CARD_PATH,
    PROTOCOL_BINDING,
    PROTOCOL_VERSION,
    RUN_PATH,
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentProvider,
    AgentSkill,
    RunError,
    RunRequest,
    RunResult,
)
from agent_core.contract.runner import execute

__all__ = [
    "CARD_PATH",
    "PROTOCOL_BINDING",
    "PROTOCOL_VERSION",
    "RUN_PATH",
    "Agent",
    "AgentCapabilities",
    "AgentCard",
    "AgentClient",
    "AgentClientError",
    "AgentError",
    "AgentInterface",
    "AgentProvider",
    "AgentSkill",
    "RunError",
    "RunRequest",
    "RunResult",
    "execute",
]
