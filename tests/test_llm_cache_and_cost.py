"""PW-8: response cache, cost estimates and Langfuse generations. HTTP mocked with respx."""

from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from agent_core.llm import (
    ChatResult,
    LangfuseRecorder,
    LLMGateway,
    LLMSettings,
    ModelPrice,
    ResponseCache,
    RetryPolicy,
    TokenUsage,
    estimate_cost,
    recorder_for,
)
from agent_core.observability.logging import configure_logging
from agent_core.observability.tracing import Tracing
from agent_core.settings import load_settings
from tests.conftest import LogCapture
from tests.test_llm_gateway import GEMINI, GEMINI_URL, GROQ, GROQ_URL, QUESTION, Sleeps, completion

USAGE = {"prompt_tokens": 1_000, "completion_tokens": 500, "total_tokens": 1_500}


class FakeObservation:
    def __init__(self) -> None:
        self.ended = False

    def end(self) -> None:
        self.ended = True


class FakeLangfuse:
    """Stands in for the Langfuse client: records every generation it is given."""

    def __init__(self) -> None:
        self.generations: list[dict[str, Any]] = []
        self.observations: list[FakeObservation] = []

    def start_observation(self, **kwargs: Any) -> FakeObservation:
        self.generations.append(kwargs)
        observation = FakeObservation()
        self.observations.append(observation)
        return observation


class BrokenRecorder:
    def record(self, request: dict[str, Any], result: ChatResult, *, name: str) -> None:
        raise RuntimeError("langfuse is down")


@pytest.fixture
async def gateway(tmp_path: Path) -> AsyncIterator[Callable[..., LLMGateway]]:
    clients: list[httpx.AsyncClient] = []

    def factory(**kwargs: Any) -> LLMGateway:
        client = httpx.AsyncClient()
        clients.append(client)
        kwargs.setdefault("cache", ResponseCache(tmp_path / "llm"))
        return LLMGateway(
            [GROQ, GEMINI],
            retry=RetryPolicy(max_attempts=1),
            client=client,
            sleep=Sleeps(),
            rand=lambda: 1.0,
            **kwargs,
        )

    yield factory
    for client in clients:
        await client.aclose()


# --- cache ----------------------------------------------------------------------------


@respx.mock
async def test_a_repeated_request_is_answered_from_the_cache(gateway: Callable[..., LLMGateway]) -> None:
    route = respx.post(GROQ_URL).mock(return_value=completion("Norris", usage=USAGE))
    llm = gateway()

    first = await llm.chat(QUESTION)
    second = await llm.chat(QUESTION)

    assert route.call_count == 1
    assert (first.cached, second.cached) == (False, True)
    assert second.text == "Norris"
    assert (second.cost_usd, second.latency_ms) == (0.0, 0.0)
    assert second.usage == first.usage


@respx.mock
async def test_any_change_to_the_request_is_a_cache_miss(gateway: Callable[..., LLMGateway]) -> None:
    route = respx.post(GROQ_URL).mock(return_value=completion("answer"))
    llm = gateway()

    await llm.chat(QUESTION)
    await llm.chat(QUESTION, temperature=0.2)
    await llm.chat([{"role": "user", "content": "Who won Monza?"}])
    await llm.chat(QUESTION, max_tokens=100)

    assert route.call_count == 4


@respx.mock
async def test_use_cache_false_bypasses_reading_and_writing(
    gateway: Callable[..., LLMGateway], tmp_path: Path
) -> None:
    route = respx.post(GROQ_URL).mock(return_value=completion("answer"))
    llm = gateway()

    await llm.chat(QUESTION, use_cache=False)
    await llm.chat(QUESTION, use_cache=False)

    assert route.call_count == 2
    assert not list((tmp_path / "llm").rglob("*.json"))


@respx.mock
async def test_a_reply_from_the_fallback_provider_is_cached_too(gateway: Callable[..., LLMGateway]) -> None:
    groq = respx.post(GROQ_URL).mock(return_value=httpx.Response(429))
    gemini = respx.post(GEMINI_URL).mock(return_value=completion("from gemini"))
    llm = gateway()

    await llm.chat(QUESTION)
    cached = await llm.chat(QUESTION)

    assert (groq.call_count, gemini.call_count) == (1, 1)
    assert (cached.provider, cached.cached) == ("gemini", True)


@respx.mock
async def test_without_a_cache_every_call_is_sent(gateway: Callable[..., LLMGateway]) -> None:
    route = respx.post(GROQ_URL).mock(return_value=completion("answer"))
    llm = gateway(cache=None)

    await llm.chat(QUESTION)
    await llm.chat(QUESTION)

    assert route.call_count == 2


@respx.mock
async def test_cache_hits_and_misses_are_logged(
    gateway: Callable[..., LLMGateway], capture: LogCapture
) -> None:
    configure_logging(load_settings(log_format="json"), stream=capture.stream)
    respx.post(GROQ_URL).mock(return_value=completion("answer", usage=USAGE))
    llm = gateway()

    await llm.chat(QUESTION)
    await llm.chat(QUESTION)

    gateway_records = [r for r in capture.records() if r["logger"] == "agent_core.llm.gateway"]
    events = [record["event"] for record in gateway_records]
    assert events == ["llm cache miss", "llm call succeeded", "llm cache hit", "llm call succeeded"]
    hit = gateway_records[2]
    assert (hit["provider"], hit["model"]) == ("groq", "groq-model")
    assert gateway_records[-1]["cached"] is True


def test_unreadable_cache_entries_are_misses(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    key = ResponseCache.key("groq", "m", {"messages": []})
    result = ChatResult(text="x", provider="groq", model="m", usage=TokenUsage(), latency_ms=1, attempts=1)

    cache.set(key, result)
    assert cache.get(key) == result
    next(tmp_path.rglob("*.json")).write_text("{broken")
    assert cache.get(key) is None


def test_cache_keys_ignore_dict_order_but_not_values() -> None:
    a = ResponseCache.key("groq", "m", {"messages": [], "temperature": 0.0, "max_tokens": 5})
    b = ResponseCache.key("groq", "m", {"max_tokens": 5, "temperature": 0.0, "messages": []})

    assert a == b
    assert a != ResponseCache.key("gemini", "m", {"messages": [], "temperature": 0.0, "max_tokens": 5})


def test_a_failed_cache_write_leaves_no_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = ResponseCache(tmp_path)
    result = ChatResult(text="x", provider="groq", model="m", usage=TokenUsage(), latency_ms=1, attempts=1)

    def explode(self: ChatResult) -> str:
        raise OSError("disk full")

    monkeypatch.setattr(ChatResult, "model_dump_json", explode)
    with pytest.raises(OSError, match="disk full"):
        cache.set("ab" * 32, result)

    assert not list(tmp_path.rglob("*.tmp"))


# --- cost -----------------------------------------------------------------------------


def test_cost_is_tokens_times_price_per_million() -> None:
    usage = TokenUsage(prompt_tokens=1_000, completion_tokens=500, total_tokens=1_500)

    assert estimate_cost(usage, ModelPrice(input=0.30, output=2.50)) == pytest.approx(0.00155)
    assert estimate_cost(usage, None) == 0.0


@respx.mock
async def test_calls_carry_their_estimated_cost(gateway: Callable[..., LLMGateway]) -> None:
    respx.post(GROQ_URL).mock(return_value=completion("a", model="served-model", usage=USAGE))
    priced = gateway(prices={"groq-model": ModelPrice(input=1.0, output=2.0)}, cache=None)
    by_reported_name = gateway(prices={"served-model": ModelPrice(input=1.0, output=0)}, cache=None)
    free = gateway(cache=None)

    assert (await priced.chat(QUESTION)).cost_usd == pytest.approx(0.002)
    assert (await by_reported_name.chat(QUESTION)).cost_usd == pytest.approx(0.001)
    assert (await free.chat(QUESTION)).cost_usd == 0.0


# --- Langfuse generations -------------------------------------------------------------


@respx.mock
async def test_every_call_is_recorded_as_a_generation(gateway: Callable[..., LLMGateway]) -> None:
    respx.post(GROQ_URL).mock(return_value=completion("Norris", model="groq-model", usage=USAGE))
    langfuse = FakeLangfuse()
    recorder = LangfuseRecorder(Tracing(enabled=True, client=langfuse))  # type: ignore[arg-type]
    llm = gateway(recorder=recorder, prices={"groq-model": ModelPrice(input=1.0, output=2.0)})

    await llm.chat(QUESTION, temperature=0.1, name="strategist.plan")
    await llm.chat(QUESTION, temperature=0.1, name="strategist.plan")  # cache hit

    first, second = langfuse.generations
    assert first["name"] == "strategist.plan"
    assert first["as_type"] == "generation"
    assert first["model"] == "groq-model"
    assert first["model_parameters"] == {"temperature": 0.1}
    assert first["input"] == QUESTION
    assert first["output"] == "Norris"
    assert first["usage_details"] == {"input": 1_000, "output": 500, "total": 1_500}
    assert first["cost_details"] == {"total": pytest.approx(0.002)}
    assert first["metadata"]["cached"] is False
    assert second["metadata"]["cached"] is True
    assert second["cost_details"] == {"total": 0.0}
    assert all(observation.ended for observation in langfuse.observations)


@respx.mock
async def test_content_can_be_left_out_of_traces(gateway: Callable[..., LLMGateway]) -> None:
    respx.post(GROQ_URL).mock(return_value=completion("secret answer", usage=USAGE))
    langfuse = FakeLangfuse()
    recorder = LangfuseRecorder(Tracing(enabled=True, client=langfuse), include_content=False)  # type: ignore[arg-type]

    await gateway(recorder=recorder).chat(QUESTION)

    generation = langfuse.generations[0]
    assert (generation["input"], generation["output"]) == (None, None)
    assert generation["usage_details"]["total"] == 1_500


@respx.mock
async def test_prompt_cache_hits_reach_langfuse(gateway: Callable[..., LLMGateway]) -> None:
    usage = {"prompt_tokens": 1_000, "completion_tokens": 500, "total_tokens": 1_500}
    with_cache = {**usage, "prompt_tokens_details": {"cached_tokens": 900}}
    respx.post(GROQ_URL).mock(return_value=completion("Norris", usage=with_cache))  # type: ignore[arg-type]
    langfuse = FakeLangfuse()
    recorder = LangfuseRecorder(Tracing(enabled=True, client=langfuse))  # type: ignore[arg-type]

    result = await gateway(recorder=recorder).chat(QUESTION)

    assert result.usage.cached_prompt_tokens == 900
    assert langfuse.generations[0]["usage_details"]["input_cached_tokens"] == 900


@respx.mock
async def test_a_tracing_failure_never_breaks_the_call(
    gateway: Callable[..., LLMGateway], capture: LogCapture
) -> None:
    configure_logging(load_settings(log_format="json"), stream=capture.stream)
    respx.post(GROQ_URL).mock(return_value=completion("still works"))

    result = await gateway(recorder=BrokenRecorder()).chat(QUESTION)

    assert result.text == "still works"
    warning = next(r for r in capture.records() if r["event"] == "llm call not recorded")
    assert warning["reason"] == "RuntimeError: langfuse is down"


def test_recorder_only_exists_when_tracing_is_enabled() -> None:
    assert recorder_for(None) is None
    assert recorder_for(Tracing(enabled=False)) is None
    assert isinstance(recorder_for(Tracing(enabled=True, client=FakeLangfuse())), LangfuseRecorder)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tracing is disabled"):
        LangfuseRecorder(Tracing(enabled=False))


# --- settings -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("environment", "mode", "enabled"),
    [
        ("development", "auto", True),
        ("production", "auto", False),
        ("test", "auto", False),
        ("production", "on", True),
        ("development", "off", False),
    ],
)
def test_cache_is_on_in_development_by_default(environment: str, mode: str, enabled: bool) -> None:
    settings = load_settings(LLMSettings, environment=environment, llm_cache=mode)

    assert settings.cache_enabled is enabled


def test_prices_are_read_as_json_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PRICES", '{"gemini-2.5-flash": {"input": 0.3, "output": 2.5}}')

    settings = load_settings(LLMSettings)

    assert settings.llm_prices == {"gemini-2.5-flash": ModelPrice(input=0.3, output=2.5)}


@respx.mock
async def test_from_settings_wires_cache_prices_and_tracing(tmp_path: Path) -> None:
    respx.post(GROQ_URL).mock(return_value=completion("a", usage=USAGE))
    settings = load_settings(
        LLMSettings,
        environment="development",
        llm_cache_dir=tmp_path,
        llm_prices={"groq-model": {"input": 1.0, "output": 0.0}},
        groq_api_key="k",
        groq_model="groq-model",
        groq_base_url="https://api.groq.test/v1",
        llm_providers="groq",
    )
    langfuse = FakeLangfuse()

    async with LLMGateway.from_settings(settings, tracing=Tracing(enabled=True, client=langfuse)) as llm:  # type: ignore[arg-type]
        first = await llm.chat(QUESTION)
        second = await llm.chat(QUESTION)

    assert first.cost_usd == pytest.approx(0.001)
    assert second.cached
    assert len(langfuse.generations) == 2


def test_cached_prompt_tokens_come_from_the_usage_details() -> None:
    usage = TokenUsage.model_validate(
        {
            "prompt_tokens": 2_000,
            "completion_tokens": 50,
            "total_tokens": 2_050,
            "prompt_tokens_details": {"cached_tokens": 1_800},
        }
    )
    assert (usage.cached_prompt_tokens, usage.uncached_prompt_tokens) == (1_800, 200)
    assert TokenUsage.model_validate({"prompt_tokens": 10}).cached_prompt_tokens == 0
    assert (
        TokenUsage.model_validate({"prompt_tokens": 10, "prompt_tokens_details": None}).cached_prompt_tokens
        == 0
    )
    assert TokenUsage(prompt_tokens=5, cached_prompt_tokens=9).uncached_prompt_tokens == 0
