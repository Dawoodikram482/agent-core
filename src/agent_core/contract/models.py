"""The agent contract's data: what an agent says about itself, and how it is asked to work.

Two halves, two conventions:

- **The card** (:class:`AgentCard`) follows the shape of the A2A protocol's Agent Card
  (camelCase JSON, served at ``/.well-known/agent-card.json``), so a supervisor, an agent
  registry or any A2A-aware tool can read what an agent offers.
- **The run API** (:class:`RunRequest`, :class:`RunResult`) is this project's own, simpler
  binding: one synchronous ``POST /v1/run`` with snake_case JSON. Its interface entry on the
  card says so (``protocolBinding: "AGENT-AVENGER-RUN"``) rather than claiming A2A transport.
"""

import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

PROTOCOL_BINDING = "AGENT-AVENGER-RUN"
"""The card's name for the run API below; not an A2A transport."""
PROTOCOL_VERSION = "1.0"
"""Version of the run API. A breaking change to RunRequest or RunResult bumps the major."""
CARD_PATH = "/.well-known/agent-card.json"
RUN_PATH = "/v1/run"


class CardModel(BaseModel):
    """Card parts: camelCase in JSON (as A2A), snake_case in Python."""

    model_config = ConfigDict(
        frozen=True, alias_generator=to_camel, populate_by_name=True, serialize_by_alias=True
    )


class AgentSkill(CardModel):
    """One thing the agent can do, as a caller (or a supervisor's router) needs to see it."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_.-]*$", description="Stable id that RunRequest.skill names.")
    name: str
    description: str = Field(description="What it does and when to use it; routers read this.")
    tags: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list, description="Example requests, in the caller's words.")
    input_modes: list[str] = Field(default_factory=lambda: ["text/plain"])
    output_modes: list[str] = Field(default_factory=lambda: ["text/plain", "application/json"])
    input_schema: dict[str, Any] | None = Field(
        default=None, description="JSON Schema of RunRequest.data for this skill, if it takes any."
    )


class AgentInterface(CardModel):
    """Where and how to call the agent."""

    url: str = Field(description="Base URL; the run endpoint is url + /v1/run.")
    protocol_binding: str = PROTOCOL_BINDING
    protocol_version: str = PROTOCOL_VERSION


class AgentProvider(CardModel):
    """Who runs the agent."""

    organization: str
    url: str | None = None


class AgentCapabilities(CardModel):
    """Optional protocol features; none are offered yet."""

    streaming: bool = False
    push_notifications: bool = False


class AgentCard(CardModel):
    """What an agent is and offers: the discovery document every agent serves."""

    name: str
    description: str
    version: str
    supported_interfaces: list[AgentInterface] = Field(default_factory=list)
    provider: AgentProvider | None = None
    documentation_url: str | None = None
    capabilities: AgentCapabilities = Field(default_factory=AgentCapabilities)
    default_input_modes: list[str] = Field(default_factory=lambda: ["text/plain"])
    default_output_modes: list[str] = Field(default_factory=lambda: ["text/plain", "application/json"])
    skills: list[AgentSkill] = Field(min_length=1)

    def skill(self, skill_id: str) -> AgentSkill | None:
        """The skill with this id, if the agent has it."""
        return next((s for s in self.skills if s.id == skill_id), None)

    def at(self, url: str) -> "AgentCard":
        """This card with its interface at ``url`` (known only once the service is running)."""
        return self.model_copy(update={"supported_interfaces": [AgentInterface(url=url.rstrip("/"))]})


class RunModel(BaseModel):
    """Run API parts: snake_case JSON; unknown fields rejected so typos fail loudly."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class RunRequest(RunModel):
    """A task for an agent."""

    skill: str = Field(description="AgentSkill.id to use.")
    input: str = Field(min_length=1, description="The request in plain language.")
    data: dict[str, Any] = Field(
        default_factory=dict, description="Structured input, per the skill's schema."
    )
    request_id: str = Field(
        default_factory=lambda: uuid.uuid4().hex,
        pattern=r"^[A-Za-z0-9_.:-]{1,128}$",
        description="Caller's id for this run; it becomes the correlation id in logs and traces.",
    )
    parent_request_id: str | None = Field(
        default=None, description="The supervisor's run this one serves, so traces can be joined."
    )


class RunError(RunModel):
    """Why a run failed."""

    code: str = Field(description="Stable machine-readable reason, e.g. unknown_skill, llm_unavailable.")
    message: str
    retryable: bool = Field(default=False, description="True when the same request may succeed later.")


class RunResult(RunModel):
    """What the agent did with a task."""

    request_id: str
    skill: str
    status: Literal["completed", "failed"]
    output: str = Field(default="", description="The answer in plain language.")
    data: dict[str, Any] = Field(default_factory=dict, description="Structured output, per the skill.")
    error: RunError | None = None
    agent: str = Field(default="", description="name/version of the agent that ran it.")
    duration_ms: float = 0.0

    @classmethod
    def completed(cls, request: RunRequest, output: str, data: dict[str, Any] | None = None) -> "RunResult":
        """A successful result for ``request``."""
        return cls(
            request_id=request.request_id,
            skill=request.skill,
            status="completed",
            output=output,
            data=data or {},
        )

    @classmethod
    def failed(cls, request: RunRequest, code: str, message: str, *, retryable: bool = False) -> "RunResult":
        """A failed result for ``request``."""
        error = RunError(code=code, message=message, retryable=retryable)
        return cls(request_id=request.request_id, skill=request.skill, status="failed", error=error)
