"""Recording LLM calls as Langfuse generations.

The gateway calls a :class:`GenerationRecorder` after every answered call, cached or not.
:class:`LangfuseRecorder` sends each one to Langfuse as a "generation" with the model,
token usage and cost, so Langfuse's dashboards show what every feature costs. Without
Langfuse keys, :func:`recorder_for` returns None and nothing is recorded.
"""

from typing import Any, Protocol

from agent_core.llm.models import ChatResult
from agent_core.observability.context import get_correlation_id
from agent_core.observability.tracing import Tracing


class GenerationRecorder(Protocol):
    """Receives every answered LLM call."""

    def record(self, request: dict[str, Any], result: ChatResult, *, name: str) -> None:
        """Record one call: the request sent and the answer received."""
        ...


class LangfuseRecorder:
    """Sends each call to Langfuse as a generation.

    ``include_content`` controls whether the messages and the reply are sent too; turn it
    off (``LLM_TRACE_CONTENT=false``) when prompts may hold private data.
    """

    def __init__(self, tracing: Tracing, *, include_content: bool = True) -> None:
        """Record through ``tracing``'s Langfuse client."""
        if tracing.client is None:
            raise ValueError("tracing is disabled; use recorder_for() to get None instead")
        self._client = tracing.client
        self._include_content = include_content

    def record(self, request: dict[str, Any], result: ChatResult, *, name: str) -> None:
        """Send one generation to Langfuse (buffered; flushed in the background)."""
        parameters: dict[str, str | int | float | bool | list[str] | None] = {
            key: value
            for key, value in request.items()
            if key != "messages" and isinstance(value, str | int | float | bool)
        }
        generation = self._client.start_observation(
            name=name,
            as_type="generation",
            model=result.model,
            model_parameters=parameters or None,
            input=request.get("messages") if self._include_content else None,
            output=result.text if self._include_content else None,
            usage_details={
                "input": result.usage.prompt_tokens,
                "output": result.usage.completion_tokens,
                "total": result.usage.total_tokens,
                **(
                    {"input_cached_tokens": result.usage.cached_prompt_tokens}
                    if result.usage.cached_prompt_tokens
                    else {}
                ),
            },
            cost_details={"total": result.cost_usd},
            metadata={
                "provider": result.provider,
                "cached": result.cached,
                "attempts": result.attempts,
                "latency_ms": round(result.latency_ms, 1),
                "correlation_id": get_correlation_id(),
            },
        )
        generation.end()


def recorder_for(tracing: Tracing | None, *, include_content: bool = True) -> LangfuseRecorder | None:
    """A Langfuse recorder when tracing is enabled, otherwise None."""
    if tracing is None or not tracing.enabled:
        return None
    return LangfuseRecorder(tracing, include_content=include_content)
