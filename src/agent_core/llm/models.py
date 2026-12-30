"""Request and response types for the LLM gateway."""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Role = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    """One message in a conversation."""

    model_config = ConfigDict(frozen=True)

    role: Role
    content: str


MessagesInput = Sequence[ChatMessage | Mapping[str, str]]


def to_messages(messages: MessagesInput) -> list[ChatMessage]:
    """Accept :class:`ChatMessage` objects or plain ``{"role": ..., "content": ...}`` dicts."""
    return [m if isinstance(m, ChatMessage) else ChatMessage.model_validate(m) for m in messages]


class TokenUsage(BaseModel):
    """Tokens used by one call, as reported by the provider (zero when not reported).

    ``cached_prompt_tokens`` is the part of ``prompt_tokens`` the provider served from its
    prompt cache (OpenAI-compatible ``usage.prompt_tokens_details.cached_tokens``). Groq
    does not count those tokens against its rate limits, so they show how far the free
    daily quota really goes.
    """

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cached_prompt_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _cached_from_details(cls, data: Any) -> Any:  # noqa: ANN401 - the provider's usage object
        if isinstance(data, dict) and "cached_prompt_tokens" not in data:
            details = data.get("prompt_tokens_details")
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
            if isinstance(cached, int) and cached >= 0:
                return {**data, "cached_prompt_tokens": cached}
        return data

    @property
    def uncached_prompt_tokens(self) -> int:
        """Prompt tokens read afresh: what a provider that skips cached tokens counts."""
        return max(self.prompt_tokens - self.cached_prompt_tokens, 0)


class ChatResult(BaseModel):
    """The answer to one chat call.

    Attributes:
        text: The reply text.
        provider: Which provider answered, e.g. ``groq``.
        model: The model that answered, as reported by the provider.
        usage: Token counts.
        latency_ms: Time for the successful request, in milliseconds.
        attempts: Requests made across all providers before this answer, including it.
        finish_reason: Why generation stopped (``stop``, ``length``...), if reported.
        cached: True when the answer came from the response cache (no request was sent).
        cost_usd: Estimated cost of the call in US dollars, from ``LLM_PRICES``; 0 for free
            tiers and for cached answers.
    """

    model_config = ConfigDict(frozen=True)

    text: str
    provider: str
    model: str
    usage: TokenUsage
    latency_ms: float = Field(ge=0)
    attempts: int = Field(ge=1)
    finish_reason: str | None = None
    cached: bool = False
    cost_usd: float = Field(default=0.0, ge=0)


class JsonChatResult[T: BaseModel](BaseModel):
    """The answer to a ``chat_json`` call: the validated object plus the raw call details."""

    model_config = ConfigDict(frozen=True)

    data: T
    result: ChatResult
