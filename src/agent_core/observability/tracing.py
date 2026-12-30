"""Optional tracing with Langfuse.

Tracing switches on only when both Langfuse keys are set. Without them,
:func:`configure_tracing` returns a disabled :class:`Tracing` and everything else keeps
working, so every service runs with or without Langfuse.

Langfuse is an optional extra: install ``agent-core[langfuse]`` where tracing is used.

:meth:`Tracing.span` groups work into one trace (an agent run, an eval question): LLM
calls and tool calls made inside it become its children, and scores can be attached to
it. With tracing off it hands back a :class:`Span` that does nothing, so callers never
branch on whether Langfuse is configured.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from agent_core.observability.logging import get_logger
from agent_core.settings import AgentSettings, load_settings

if TYPE_CHECKING:
    from langfuse import Langfuse

log = get_logger(__name__)


class TracingUnavailableError(RuntimeError):
    """Raised when Langfuse keys are set but the ``langfuse`` package is not installed."""


SpanType = Literal["span", "agent", "tool", "chain", "retriever", "evaluator", "guardrail"]


class Span:
    """One Langfuse observation, or a stand-in that does nothing when tracing is off."""

    def __init__(self, observation: Any = None, client: Langfuse | None = None) -> None:  # noqa: ANN401
        self._observation = observation
        self._client = client

    @property
    def trace_id(self) -> str | None:
        """The id of the trace this span belongs to; None when tracing is off."""
        return getattr(self._observation, "trace_id", None) if self._observation is not None else None

    @property
    def url(self) -> str | None:
        """A link to the trace in Langfuse; None when tracing is off."""
        if self._client is None or self.trace_id is None:
            return None
        return self._client.get_trace_url(trace_id=self.trace_id)

    def update(self, **fields: Any) -> None:  # noqa: ANN401 - Langfuse's own fields (output, metadata, level...)
        """Set fields on the span (``output``, ``metadata``, ``level``...)."""
        if self._observation is not None:
            self._observation.update(**fields)

    def score(self, name: str, value: float | str, *, comment: str | None = None) -> None:
        """Attach a score to the whole trace, e.g. an eval's correctness."""
        if self._observation is not None:
            self._observation.score_trace(name=name, value=value, comment=comment)


@dataclass(frozen=True)
class Tracing:
    """Handle to the tracing backend.

    Attributes:
        enabled: True when traces are sent to Langfuse.
        client: The Langfuse client when enabled, otherwise None.
    """

    enabled: bool
    client: Langfuse | None = None

    @contextmanager
    def span(
        self,
        name: str,
        *,
        as_type: SpanType = "span",
        input: Any = None,  # noqa: ANN401 - Langfuse's own field name
        metadata: dict[str, Any] | None = None,
        tags: Sequence[str] = (),
        session_id: str | None = None,
    ) -> Iterator[Span]:
        """Open a span; everything traced inside it (LLM calls, nested spans) is its child.

        ``tags`` and ``session_id`` apply to the whole trace, so Langfuse can filter on them
        (an eval run's id as the session, the question's kind as a tag). Exceptions inside
        mark the span as an error and propagate.
        """
        if self.client is None:
            yield Span()
            return
        with ExitStack() as stack:
            if tags or session_id:
                from langfuse import propagate_attributes

                stack.enter_context(propagate_attributes(tags=list(tags) or None, session_id=session_id))
            observation = stack.enter_context(
                self.client.start_as_current_observation(
                    name=name, as_type=as_type, input=input, metadata=metadata
                )
            )
            span = Span(observation, self.client)
            try:
                yield span
            except BaseException as error:
                span.update(level="ERROR", status_message=str(error)[:500])
                raise

    def flush(self) -> None:
        """Send any buffered traces now. Does nothing when tracing is disabled."""
        if self.client is not None:
            self.client.flush()

    def shutdown(self) -> None:
        """Flush and stop the tracing client; call once when the process exits."""
        if self.client is not None:
            self.client.shutdown()


def configure_tracing(settings: AgentSettings | None = None) -> Tracing:
    """Start Langfuse tracing when its keys are set; otherwise return a disabled handle.

    Args:
        settings: Langfuse keys, server URL, environment and service name. Loaded from
            the environment when omitted.

    Raises:
        TracingUnavailableError: If the keys are set but ``langfuse`` is not installed.
    """
    settings = settings or load_settings()
    if not settings.tracing_configured:
        log.info("tracing disabled", reason="Langfuse keys not set")
        return Tracing(enabled=False)

    try:
        from langfuse import Langfuse  # optional dependency, imported only when tracing is on
    except ImportError as exc:
        msg = (
            "Langfuse keys are set but the 'langfuse' package is not installed. "
            "Install agent-core with the langfuse extra: agent-core[langfuse]"
        )
        raise TracingUnavailableError(msg) from exc

    public_key = settings.langfuse_public_key
    secret_key = settings.langfuse_secret_key
    if public_key is None or secret_key is None:  # pragma: no cover - ruled out by tracing_configured
        return Tracing(enabled=False)

    client = Langfuse(
        public_key=public_key.get_secret_value(),
        secret_key=secret_key.get_secret_value(),
        base_url=str(settings.langfuse_base_url),
        environment=settings.environment,
    )
    log.info("tracing enabled", backend="langfuse", base_url=str(settings.langfuse_base_url))
    return Tracing(enabled=True, client=client)
