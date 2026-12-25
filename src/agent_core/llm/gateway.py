"""The LLM gateway: one async client for every OpenAI-compatible provider, with fallback.

How a call is routed:

1. Pool entries (``provider:model``) are tried in order (default Groq, then Gemini).
2. HTTP 429 (rate limited) moves on to the next entry immediately, and the entry is
   skipped until its limit resets: the time comes from ``retry-after``, Groq's
   ``x-ratelimit-reset-*`` headers or Gemini's ``retryDelay``, else a default cooldown.
   When every entry is rate limited, the gateway waits for the earliest reset (up to
   ``rate_limit_max_wait_seconds`` per call) and tries again.
3. Timeouts, connection errors, 5xx responses and malformed replies are retried with
   exponential backoff and full jitter, up to ``max_attempts`` per provider, then the
   gateway falls back to the next provider.
4. A 400 that rejects what the *model* generated, not what we sent (Groq's
   ``tool_use_failed`` and ``json_validate_failed``: a tool call nobody offered, JSON that
   does not parse) is retried once on the same entry, straight away, then the gateway
   moves on. These failures come and go (gpt-oss on Groq fails roughly one call in ten,
   even with strict structured outputs), so a second try usually works.
5. Any other 4xx (bad request, bad key, unknown model) raises :class:`LLMRequestError`
   straight away: retrying or falling back would only hide the mistake.
6. An empty answer cut off by ``max_tokens`` (a reasoning model that spent the whole
   limit thinking) raises :class:`OutputTruncatedError` straight away, for the same reason.
7. If no provider answers, :class:`AllProvidersFailedError` lists what happened at each.

Each provider has its own concurrency cap, shared by its models, so a burst of calls
cannot exceed what its free tier tolerates.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from types import TracebackType
from typing import Any, Self

import httpx
from pydantic import BaseModel, ValidationError

from agent_core.llm.cache import ResponseCache
from agent_core.llm.cost import ModelPrice, estimate_cost, price_for
from agent_core.llm.errors import (
    AllProvidersFailedError,
    InvalidJSONResponseError,
    LLMRequestError,
    NoProvidersConfiguredError,
    OutputTruncatedError,
    ProviderFailure,
)
from agent_core.llm.models import (
    ChatMessage,
    ChatResult,
    JsonChatResult,
    MessagesInput,
    TokenUsage,
    to_messages,
)
from agent_core.llm.recording import GenerationRecorder, recorder_for
from agent_core.llm.settings import LLMSettings, ProviderConfig
from agent_core.observability.logging import get_logger
from agent_core.observability.tracing import Tracing

log = get_logger(__name__)

Sleep = Callable[[float], Awaitable[None]]

_JSON_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)
_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_MAX_WAIT_ROUNDS = 10


@dataclass(frozen=True)
class RetryPolicy:
    """How often and how patiently to retry one provider.

    Attributes:
        max_attempts: Requests per provider before falling back (1 = no retries).
        backoff_base_seconds: Upper bound of the first wait; doubles each retry.
        backoff_max_seconds: Cap on any single wait.
    """

    max_attempts: int = 3
    backoff_base_seconds: float = 0.5
    backoff_max_seconds: float = 8.0

    def delay(self, attempt: int, rand: float) -> float:
        """Wait before retry number ``attempt`` (1-based), with full jitter.

        ``rand`` is a number in [0, 1); the wait is a random fraction of the exponential cap,
        which spreads retries out when many calls fail at once.
        """
        cap: float = min(self.backoff_max_seconds, self.backoff_base_seconds * 2.0 ** (attempt - 1))
        return rand * cap


class _RetryableError(Exception):
    """An attempt failed in a way worth retrying (internal)."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class _FailedGenerationError(Exception):
    """The provider refused the model's own output (internal); try the next entry."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


FAILED_GENERATION_CODES = frozenset({"tool_use_failed", "json_validate_failed"})
"""Error codes for a 400 caused by what the model generated, not by the request (Groq)."""

FAILED_GENERATION_TRIES = 2
"""Tries per entry for a refused reply: one retry, since these failures are intermittent."""


class _RateLimitedError(Exception):
    """The provider answered 429 (internal); ``retry_after`` is when it says to retry."""

    def __init__(self, retry_after: float | None) -> None:
        self.retry_after = retry_after
        super().__init__("rate limited")


class LLMGateway:
    """Async chat client over several OpenAI-compatible providers, with fallback.

    Create it from settings and use it as an async context manager so the HTTP
    connections are closed::

        async with LLMGateway.from_settings(load_settings(LLMSettings)) as llm:
            result = await llm.chat([{"role": "user", "content": "Who won Monza 2026?"}])
    """

    def __init__(
        self,
        providers: list[ProviderConfig],
        *,
        retry: RetryPolicy | None = None,
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
        sleep: Sleep = asyncio.sleep,
        rand: Callable[[], float] = random.random,
        cache: ResponseCache | None = None,
        prices: Mapping[str, ModelPrice] | None = None,
        recorder: GenerationRecorder | None = None,
        rate_limit_max_wait_seconds: float = 30.0,
        default_cooldown_seconds: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
        wallclock: Callable[[], float] = time.time,
    ) -> None:
        """Create a gateway.

        Args:
            providers: Providers in fallback order; usually ``settings.provider_configs()``.
            retry: Retry policy per provider.
            timeout_seconds: Timeout for each HTTP request.
            client: HTTP client to use (tests pass one); the gateway creates and owns one otherwise.
            sleep: Awaitable used to wait between retries (tests pass a fake).
            rand: Source of random numbers in [0, 1) for jitter.
            cache: Response cache; None disables caching.
            prices: Prices per model for cost estimates; models not listed cost 0.
            recorder: Receives every answered call (e.g. Langfuse); None records nothing.
            rate_limit_max_wait_seconds: Most time one call waits in total for rate limits to
                reset when every entry is limited; 0 never waits.
            default_cooldown_seconds: How long to skip an entry after a 429 that does not
                say when to retry.
            clock: Monotonic seconds, for cooldowns (tests pass a fake).
            wallclock: Unix time, to read ``retry-after`` given as an HTTP date.

        Raises:
            NoProvidersConfiguredError: If ``providers`` is empty.
        """
        if not providers:
            msg = "No LLM provider has an API key. Set GROQ_API_KEY or GEMINI_API_KEY (see LLM_PROVIDERS)."
            raise NoProvidersConfiguredError(msg)
        self._providers = providers
        self._retry = retry or RetryPolicy()
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)
        self._owns_client = client is None
        self._sleep = sleep
        self._rand = rand
        self._cache = cache
        self._prices = dict(prices or {})
        self._recorder = recorder
        self._limits = {p.name: asyncio.Semaphore(p.max_concurrency) for p in providers}
        self._max_wait = rate_limit_max_wait_seconds
        self._default_cooldown = default_cooldown_seconds
        self._clock = clock
        self._wallclock = wallclock
        self._cooldown_until: dict[str, float] = {}

    @classmethod
    def from_settings(
        cls,
        settings: LLMSettings,
        *,
        client: httpx.AsyncClient | None = None,
        tracing: Tracing | None = None,
    ) -> Self:
        """Build a gateway from :class:`LLMSettings`.

        Pass the ``Tracing`` from :func:`~agent_core.bootstrap` to record every call in
        Langfuse; the response cache follows ``LLM_CACHE`` and ``ENVIRONMENT``.
        """
        retry = RetryPolicy(
            max_attempts=settings.llm_max_attempts,
            backoff_base_seconds=settings.llm_backoff_base_seconds,
            backoff_max_seconds=settings.llm_backoff_max_seconds,
        )
        return cls(
            settings.provider_configs(),
            retry=retry,
            timeout_seconds=settings.llm_timeout_seconds,
            client=client,
            cache=ResponseCache(settings.llm_cache_dir) if settings.cache_enabled else None,
            prices=settings.llm_prices,
            recorder=recorder_for(tracing, include_content=settings.llm_trace_content),
            rate_limit_max_wait_seconds=settings.llm_rate_limit_max_wait_seconds,
            default_cooldown_seconds=settings.llm_rate_limit_default_cooldown_seconds,
        )

    @property
    def providers(self) -> list[str]:
        """Provider names in fallback order (a provider with several models appears once)."""
        return list(dict.fromkeys(p.name for p in self._providers))

    @property
    def pool(self) -> list[str]:
        """Pool entries in fallback order, as ``provider:model``."""
        return [p.label for p in self._providers]

    def cooling_down(self) -> dict[str, float]:
        """Entries currently skipped after a rate limit, with seconds left."""
        now = self._clock()
        return {label: round(until - now, 3) for label, until in self._cooldown_until.items() if until > now}

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the HTTP client if the gateway created it."""
        if self._owns_client:
            await self._client.aclose()

    async def chat(
        self,
        messages: MessagesInput,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_cache: bool = True,
        name: str = "llm.chat",
        **options: Any,  # noqa: ANN401 - passed through to the provider unchanged
    ) -> ChatResult:
        """Send a chat request, falling back across providers.

        Args:
            messages: The conversation, as :class:`ChatMessage` objects or role/content dicts.
            temperature: Sampling temperature; provider default when omitted.
            max_tokens: Maximum tokens to generate; provider default when omitted.
            use_cache: False skips the response cache for this call (no read, no write).
            name: Name of the call in traces, e.g. ``strategist.plan``.
            **options: Extra OpenAI-compatible fields (e.g. ``response_format``, ``stop``).

        Raises:
            LLMRequestError: A provider rejected the request itself (not retried).
            OutputTruncatedError: The model used up ``max_tokens`` before answering.
            AllProvidersFailedError: No provider produced an answer.
        """
        payload_base: dict[str, Any] = {"messages": [m.model_dump() for m in to_messages(messages)]}
        if temperature is not None:
            payload_base["temperature"] = temperature
        if max_tokens is not None:
            payload_base["max_tokens"] = max_tokens
        payload_base.update(options)

        cache = self._cache if use_cache else None
        if cache is not None:
            cached = self._from_cache(cache, payload_base)
            if cached is not None:
                self._finish(payload_base, cached, name)
                return cached

        total_attempts = 0
        waited = 0.0
        given_up: dict[str, ProviderFailure] = {}  # failed this call for a reason other than a rate limit
        rounds = 0
        while True:
            rounds += 1
            failures: list[ProviderFailure] = []
            for provider in self._providers:
                if provider.label in given_up:
                    failures.append(given_up[provider.label])
                    continue
                left = self._cooldown_left(provider)
                if left > 0:
                    failures.append(ProviderFailure(provider.label, "rate limited, cooling down", 0, left))
                    continue
                attempts = 0
                reason = "no attempt made"
                retry_after: float | None = None
                while attempts < self._retry.max_attempts:
                    attempts += 1
                    total_attempts += 1
                    try:
                        result = await self._attempt(provider, payload_base, total_attempts)
                    except _RateLimitedError as exc:
                        retry_after = self._cool_down(provider, exc.retry_after)
                        reason = "rate limited (HTTP 429)"
                        break
                    except _FailedGenerationError as exc:
                        reason = exc.reason
                        if attempts < min(FAILED_GENERATION_TRIES, self._retry.max_attempts):
                            continue
                        break
                    except _RetryableError as exc:
                        reason = exc.reason
                        log.warning(
                            "llm attempt failed", provider=provider.label, attempt=attempts, reason=reason
                        )
                        if attempts < self._retry.max_attempts:
                            await self._sleep(self._retry.delay(attempts, self._rand()))
                        continue
                    price = price_for(self._prices, provider.model, result.model)
                    result = result.model_copy(update={"cost_usd": estimate_cost(result.usage, price)})
                    if cache is not None:
                        cache.set(ResponseCache.key(provider.name, provider.model, payload_base), result)
                    self._finish(payload_base, result, name)
                    return result
                failure = ProviderFailure(provider.label, reason, attempts, retry_after)
                if retry_after is None:
                    given_up[provider.label] = failure
                failures.append(failure)
                log.warning("llm falling back", provider=provider.label, reason=reason)

            wait = self._wait_for(failures, waited)
            if wait is None or rounds == _MAX_WAIT_ROUNDS:
                raise AllProvidersFailedError(failures)
            log.warning(
                "llm waiting for a rate limit to reset", wait_s=round(wait, 2), waited_s=round(waited, 2)
            )
            await self._sleep(wait)
            waited += wait

    def _cooldown_left(self, provider: ProviderConfig) -> float:
        return max(0.0, self._cooldown_until.get(provider.label, 0.0) - self._clock())

    def _cool_down(self, provider: ProviderConfig, retry_after: float | None) -> float:
        """Skip ``provider`` until its limit resets; returns the cooldown in seconds."""
        cooldown = retry_after if retry_after is not None else self._default_cooldown
        self._cooldown_until[provider.label] = self._clock() + cooldown
        log.warning(
            "llm provider rate limited",
            provider=provider.label,
            cooldown_s=round(cooldown, 2),
            source="provider" if retry_after is not None else "default",
        )
        return cooldown

    def _wait_for(self, failures: list[ProviderFailure], waited: float) -> float | None:
        """How long to wait before another round, or None to give up now.

        The wait is the time left on the earliest cooldown, measured now: other entries'
        retries in this round may already have used part of it.
        """
        now = self._clock()
        limited = {f.provider for f in failures if f.retry_after_s is not None}
        resets = [self._cooldown_until[label] - now for label in limited if label in self._cooldown_until]
        if not resets:
            return None
        wait = max(min(resets), 0.05)  # never spin on a zero wait
        return wait if waited + wait <= self._max_wait else None

    def _from_cache(self, cache: ResponseCache, request: dict[str, Any]) -> ChatResult | None:
        """A cached answer from any configured provider, in fallback order."""
        for provider in self._providers:
            hit = cache.get(ResponseCache.key(provider.name, provider.model, request))
            if hit is not None:
                log.info("llm cache hit", provider=provider.name, model=provider.model)
                return hit.model_copy(update={"cached": True, "cost_usd": 0.0, "latency_ms": 0.0})
        log.info("llm cache miss")
        return None

    def _finish(self, request: dict[str, Any], result: ChatResult, name: str) -> None:
        """Log the call and hand it to the recorder; recording never breaks a call."""
        log.info(
            "llm call succeeded",
            name=name,
            provider=result.provider,
            model=result.model,
            prompt_tokens=result.usage.prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
            cost_usd=result.cost_usd,
            cached=result.cached,
            latency_ms=round(result.latency_ms, 1),
            attempts=result.attempts,
        )
        if self._recorder is None:
            return
        try:
            self._recorder.record(request, result, name=name)
        except Exception as exc:
            log.warning("llm call not recorded", reason=f"{type(exc).__name__}: {exc}")

    async def chat_json[T: BaseModel](
        self,
        messages: MessagesInput,
        schema: type[T],
        *,
        temperature: float | None = 0.0,
        max_tokens: int | None = None,
        **options: Any,  # noqa: ANN401 - passed through to the provider unchanged
    ) -> JsonChatResult[T]:
        """Ask for a JSON reply and validate it against a Pydantic model.

        The schema is added to the conversation as a system message and JSON mode is
        requested. If the reply is not valid JSON for the schema, the model is shown the
        error and asked once more.

        Raises:
            InvalidJSONResponseError: The second reply was still invalid.
            LLMRequestError, AllProvidersFailedError: As for :meth:`chat`.
        """
        conversation = [_schema_instruction(schema), *to_messages(messages)]
        options.setdefault("response_format", {"type": "json_object"})

        result = await self.chat(conversation, temperature=temperature, max_tokens=max_tokens, **options)
        try:
            return JsonChatResult(data=_parse_json(result.text, schema), result=result)
        except ValidationError as first_error:
            log.warning("llm reply did not match schema; retrying once", schema=schema.__name__)
            retry_conversation = [
                *conversation,
                ChatMessage(role="assistant", content=result.text),
                ChatMessage(
                    role="user",
                    content=(
                        "That reply was not valid JSON for the schema. Errors:\n"
                        f"{_summarise(first_error)}\n"
                        "Reply again with only the corrected JSON object."
                    ),
                ),
            ]

        result = await self.chat(
            retry_conversation, temperature=temperature, max_tokens=max_tokens, **options
        )
        try:
            return JsonChatResult(data=_parse_json(result.text, schema), result=result)
        except ValidationError as second_error:
            raise InvalidJSONResponseError(schema.__name__, _summarise(second_error)) from None

    async def _attempt(
        self, provider: ProviderConfig, payload_base: dict[str, Any], attempt_no: int
    ) -> ChatResult:
        payload = {"model": provider.model, **payload_base}
        headers = {"Authorization": f"Bearer {provider.api_key.get_secret_value()}"}
        async with self._limits[provider.name]:
            started = time.perf_counter()
            try:
                response = await self._client.post(
                    provider.chat_completions_url, json=payload, headers=headers
                )
            except httpx.TimeoutException as exc:
                raise _RetryableError("timed out") from exc
            except httpx.TransportError as exc:
                raise _RetryableError(f"connection error ({type(exc).__name__})") from exc
            latency_ms = (time.perf_counter() - started) * 1000

        status = response.status_code
        if status == 429:
            raise _RateLimitedError(retry_after_seconds(response, self._wallclock()))
        if status >= 500:
            raise _RetryableError(f"server error (HTTP {status})")
        if status == 400 and _is_failed_generation(response):
            reason = f"reply rejected by the provider: {_error_detail(response)}"
            log.warning("llm reply rejected", provider=provider.label, reason=reason)
            raise _FailedGenerationError(reason)
        if status >= 400:
            error = LLMRequestError(provider.name, status, _error_detail(response))
            log.error("llm request rejected", provider=provider.name, status=status, detail=error.detail)
            raise error

        try:
            body = response.json()
            choice = body["choices"][0]
            text = choice["message"].get("content")
            finish_reason = choice.get("finish_reason")
            if finish_reason == "length" and not text:
                truncated = OutputTruncatedError(
                    provider.name, provider.model, payload_base.get("max_tokens")
                )
                log.error("llm output truncated", provider=provider.name, model=provider.model)
                raise truncated
            if not isinstance(text, str):
                raise TypeError("content is not text")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise _RetryableError("malformed response") from exc

        return ChatResult(
            text=text,
            provider=provider.name,
            model=str(body.get("model") or provider.model),
            usage=TokenUsage.model_validate(body.get("usage") or {}),
            latency_ms=latency_ms,
            attempts=attempt_no,
            finish_reason=finish_reason,
        )


def retry_after_seconds(response: httpx.Response, now: float) -> float | None:
    """When a 429 response says to retry, in seconds from now; None if it does not say.

    Read in this order: the standard ``retry-after`` header (seconds or an HTTP date);
    Groq's ``x-ratelimit-reset-tokens`` / ``-requests`` (``7.66s``, ``2m59.56s``), the one
    whose ``x-ratelimit-remaining-*`` is 0, else the token reset; Gemini's ``retryDelay``
    (``"17s"``) in the error body's details.
    """
    headers = response.headers
    raw = headers.get("retry-after")
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            try:
                return max(0.0, parsedate_to_datetime(raw).timestamp() - now)
            except (TypeError, ValueError):
                pass
    exhausted = [
        kind
        for kind in ("tokens", "requests")
        if headers.get(f"x-ratelimit-remaining-{kind}", "").strip() == "0"
    ]
    for kind in exhausted or ["tokens"]:
        seconds = parse_duration(headers.get(f"x-ratelimit-reset-{kind}", ""))
        if seconds is not None:
            return seconds
    return _retry_delay_in_body(response)


def parse_duration(text: str) -> float | None:
    """``1h2m3.5s`` / ``7.66s`` / ``120ms`` / ``42`` as seconds; None if it is not one."""
    text = text.strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    parts = _DURATION_PART.findall(text)
    if not parts or "".join(value + unit for value, unit in parts) != text:
        return None
    scale = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
    return sum(float(value) * scale[unit] for value, unit in parts)


def _retry_delay_in_body(response: httpx.Response) -> float | None:
    try:
        body = response.json()
    except ValueError:
        return None
    errors = body if isinstance(body, list) else [body]
    for item in errors:
        error = item.get("error", item) if isinstance(item, dict) else None
        details = error.get("details", []) if isinstance(error, dict) else []
        for detail in details if isinstance(details, list) else []:
            if isinstance(detail, dict) and isinstance(detail.get("retryDelay"), str):
                return parse_duration(detail["retryDelay"])
    return None


def _schema_instruction(schema: type[BaseModel]) -> ChatMessage:
    schema_json = json.dumps(schema.model_json_schema(), separators=(",", ":"))
    return ChatMessage(
        role="system",
        content=(
            "Reply with only a JSON object, no prose and no code fences. "
            f"It must match this JSON Schema: {schema_json}"
        ),
    )


def _parse_json[T: BaseModel](text: str, schema: type[T]) -> T:
    fenced = _JSON_FENCE.match(text)
    return schema.model_validate_json(fenced.group(1) if fenced else text.strip())


def _summarise(error: ValidationError, limit: int = 5) -> str:
    lines = []
    for item in error.errors(include_input=False, include_url=False)[:limit]:
        location = ".".join(str(part) for part in item["loc"]) or "(root)"
        lines.append(f"- {location}: {item['msg']}")
    return "\n".join(lines)


def _is_failed_generation(response: httpx.Response) -> bool:
    """True if a 400 is about the model's output (a ``failed_generation``), not our request."""
    try:
        body = response.json()
    except ValueError:
        return False
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return False
    return error.get("code") in FAILED_GENERATION_CODES or "failed_generation" in error


def _error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:200] or response.reason_phrase
    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict) and "message" in error:
            return str(error["message"])[:200]
        if isinstance(error, list) and error and isinstance(error[0], dict):
            return str(error[0].get("error", {}).get("message", error[0]))[:200]
    return str(body)[:200]
