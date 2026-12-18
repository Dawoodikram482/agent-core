"""Model pools, cooldowns after a 429 and waiting for the earliest reset."""

import json
from collections.abc import Callable

import httpx
import pytest
import respx
from pydantic import SecretStr, ValidationError

from agent_core.llm import AllProvidersFailedError, LLMGateway, LLMSettings, ProviderConfig
from agent_core.llm.gateway import parse_duration, retry_after_seconds
from agent_core.settings import load_settings
from tests.test_llm_gateway import GEMINI, GEMINI_URL, GROQ_URL, QUESTION, Sleeps, completion

NOW = 1_766_000_000.0


def groq(model: str) -> ProviderConfig:
    return ProviderConfig(
        name="groq", base_url="https://api.groq.test/v1", api_key=SecretStr("k"), model=model
    )


BIG, SMALL = groq("gpt-oss-120b"), groq("gpt-oss-20b")


def limited(retry_after: str | None = None, **headers: str) -> httpx.Response:
    if retry_after is not None:
        headers["retry-after"] = retry_after
    return httpx.Response(429, headers=headers, json={"error": {"message": "Rate limit reached"}})


class ByModel:
    """respx side effect: answers per model from a queue of responses."""

    def __init__(self, **queues: list[httpx.Response]) -> None:
        self.queues = queues
        self.calls: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        self.calls.append(model)
        return self.queues[model].pop(0)


@pytest.fixture
def sleeps() -> Sleeps:
    return Sleeps()


@pytest.fixture
def make_pool(sleeps: Sleeps) -> Callable[..., LLMGateway]:
    def factory(
        *providers: ProviderConfig, max_wait: float = 30.0, default_cooldown: float = 10.0
    ) -> LLMGateway:
        return LLMGateway(
            list(providers or (BIG, SMALL, GEMINI)),
            client=httpx.AsyncClient(),
            sleep=sleeps,
            rand=lambda: 1.0,
            rate_limit_max_wait_seconds=max_wait,
            default_cooldown_seconds=default_cooldown,
            clock=sleeps.clock,
            wallclock=lambda: NOW,
        )

    return factory


# --- reading when to retry ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("7.66s", 7.66), ("2m59.56s", 179.56), ("1h0m0s", 3600.0), ("120ms", 0.12), ("42", 42.0), ("1m", 60.0)],
)
def test_durations(text: str, seconds: float) -> None:
    assert parse_duration(text) == pytest.approx(seconds)


@pytest.mark.parametrize("text", ["", "soon", "1x", "7.66s later"])
def test_not_durations(text: str) -> None:
    assert parse_duration(text) is None


@pytest.mark.parametrize(
    ("response", "seconds"),
    [
        (limited("7"), 7.0),
        (limited("0.5"), 0.5),
        (limited("Thu, 18 Dec 2025 19:33:40 GMT"), max(0.0, 1_766_086_420.0 - NOW)),
        (limited("garbage", **{"x-ratelimit-reset-tokens": "3.2s"}), 3.2),
        (
            limited(
                **{
                    "x-ratelimit-remaining-tokens": "0",
                    "x-ratelimit-reset-tokens": "7.66s",
                    "x-ratelimit-reset-requests": "2m59.56s",
                }
            ),
            7.66,
        ),
        (
            limited(
                **{
                    "x-ratelimit-remaining-requests": "0",
                    "x-ratelimit-reset-tokens": "7.66s",
                    "x-ratelimit-reset-requests": "2m59.56s",
                }
            ),
            179.56,
        ),
        (
            httpx.Response(429, json=[{"error": {"details": [{"@type": "RetryInfo", "retryDelay": "17s"}]}}]),
            17.0,
        ),
        (httpx.Response(429, json={"error": {"details": [{"retryDelay": "1.5s"}]}}), 1.5),
    ],
)
def test_when_to_retry_is_read_from_headers_and_body(response: httpx.Response, seconds: float) -> None:
    assert retry_after_seconds(response, NOW) == pytest.approx(seconds)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(429),
        httpx.Response(429, text="slow down"),
        httpx.Response(429, json={"error": {"details": "none"}}),
        httpx.Response(429, json=["text"]),
        httpx.Response(429, json={"error": {"details": ["text", {"reason": "QUOTA"}]}}),
    ],
)
def test_no_hint_means_none(response: httpx.Response) -> None:
    assert retry_after_seconds(response, NOW) is None


# --- the pool -----------------------------------------------------------------------------------


@respx.mock
async def test_a_rate_limited_model_falls_back_to_the_next_model_of_the_pool(
    make_pool: Callable[..., LLMGateway],
) -> None:
    groq_api = ByModel(**{"gpt-oss-120b": [limited("7")], "gpt-oss-20b": [completion("VER won.")]})
    respx.post(GROQ_URL).mock(side_effect=groq_api)
    gateway = make_pool()

    result = await gateway.chat(QUESTION)

    assert (result.text, result.provider) == ("VER won.", "groq")
    assert groq_api.calls == ["gpt-oss-120b", "gpt-oss-20b"]
    assert gateway.cooling_down() == {"groq:gpt-oss-120b": 7.0}
    assert gateway.pool == ["groq:gpt-oss-120b", "groq:gpt-oss-20b", "gemini:gemini-model"]
    assert gateway.providers == ["groq", "gemini"]


@respx.mock
async def test_a_cooling_model_is_skipped_until_its_reset(
    make_pool: Callable[..., LLMGateway], sleeps: Sleeps
) -> None:
    groq_api = ByModel(
        **{
            "gpt-oss-120b": [limited("7"), completion("third")],
            "gpt-oss-20b": [completion("first"), completion("second")],
        }
    )
    respx.post(GROQ_URL).mock(side_effect=groq_api)
    gateway = make_pool()

    first = await gateway.chat(QUESTION)
    second = await gateway.chat(QUESTION)  # 120b still cooling: not even asked
    sleeps.now += 7.0
    third = await gateway.chat(QUESTION)

    assert [first.text, second.text, third.text] == ["first", "second", "third"]
    assert groq_api.calls == ["gpt-oss-120b", "gpt-oss-20b", "gpt-oss-20b", "gpt-oss-120b"]
    assert gateway.cooling_down() == {}


@respx.mock
async def test_when_every_entry_is_limited_it_waits_for_the_earliest_reset(
    make_pool: Callable[..., LLMGateway], sleeps: Sleeps
) -> None:
    groq_api = ByModel(
        **{"gpt-oss-120b": [limited("9")], "gpt-oss-20b": [limited("4"), completion("after the wait")]}
    )
    respx.post(GROQ_URL).mock(side_effect=groq_api)

    result = await make_pool(BIG, SMALL).chat(QUESTION)

    assert result.text == "after the wait"
    assert sleeps.delays == [4.0]
    assert groq_api.calls == ["gpt-oss-120b", "gpt-oss-20b", "gpt-oss-20b"]


@respx.mock
async def test_a_reset_beyond_the_wait_budget_fails_at_once(
    make_pool: Callable[..., LLMGateway], sleeps: Sleeps
) -> None:
    respx.post(GROQ_URL).mock(
        side_effect=ByModel(**{"gpt-oss-120b": [limited("45")], "gpt-oss-20b": [limited("60")]})
    )

    with pytest.raises(AllProvidersFailedError) as caught:
        await make_pool(BIG, SMALL, max_wait=30).chat(QUESTION)

    assert sleeps.delays == []
    assert caught.value.retry_after_s == 45.0
    assert [f.retry_after_s for f in caught.value.failures] == [45.0, 60.0]


@respx.mock
async def test_after_a_wait_only_rate_limited_entries_are_tried_again(
    make_pool: Callable[..., LLMGateway], sleeps: Sleeps
) -> None:
    respx.post(GROQ_URL).mock(side_effect=ByModel(**{"gpt-oss-120b": [limited("2"), completion("ok")]}))
    gemini = respx.post(GEMINI_URL).mock(side_effect=httpx.ReadTimeout("slow"))

    result = await make_pool(BIG, GEMINI).chat(QUESTION)

    assert result.text == "ok"
    assert gemini.call_count == 3  # its three attempts, not three more after the wait
    assert sleeps.delays == [0.5, 1.0, 0.5]  # gemini's two backoffs, then what is left of groq's 2 s


@respx.mock
async def test_entries_that_failed_otherwise_are_skipped_in_later_rounds(
    make_pool: Callable[..., LLMGateway], sleeps: Sleeps
) -> None:
    gemini = respx.post(GEMINI_URL).mock(return_value=httpx.Response(503))
    respx.post(GROQ_URL).mock(side_effect=ByModel(**{"gpt-oss-120b": [limited("2"), completion("ok")]}))

    result = await make_pool(GEMINI, BIG).chat(QUESTION)

    assert result.text == "ok"
    assert gemini.call_count == 3  # not asked again after the wait
    assert sleeps.delays == [0.5, 1.0, 2.0]


@respx.mock
async def test_failures_without_rate_limits_never_wait(
    make_pool: Callable[..., LLMGateway], sleeps: Sleeps
) -> None:
    respx.post(GROQ_URL).mock(return_value=httpx.Response(503))

    with pytest.raises(AllProvidersFailedError) as caught:
        await make_pool(BIG).chat(QUESTION)

    assert sleeps.delays == [0.5, 1.0]  # backoffs only
    assert caught.value.retry_after_s is None


@respx.mock
async def test_a_429_without_a_hint_cools_down_by_default(make_pool: Callable[..., LLMGateway]) -> None:
    respx.post(GROQ_URL).mock(side_effect=ByModel(**{"gpt-oss-120b": [limited()]}))

    with pytest.raises(AllProvidersFailedError) as caught:
        await make_pool(BIG, max_wait=0, default_cooldown=12).chat(QUESTION)

    assert caught.value.retry_after_s == 12.0
    assert (
        str(caught.value.failures[0])
        == "groq:gpt-oss-120b: rate limited (HTTP 429) (1 attempt, retry in 12.0 s)"
    )


@respx.mock
async def test_skipped_entries_report_their_remaining_cooldown(
    make_pool: Callable[..., LLMGateway], sleeps: Sleeps
) -> None:
    respx.post(GROQ_URL).mock(side_effect=ByModel(**{"gpt-oss-120b": [limited("20")]}))
    gateway = make_pool(BIG, max_wait=0)
    with pytest.raises(AllProvidersFailedError):
        await gateway.chat(QUESTION)
    sleeps.now += 5

    with pytest.raises(AllProvidersFailedError) as caught:
        await gateway.chat(QUESTION)

    (failure,) = caught.value.failures
    assert (failure.reason, failure.attempts, failure.retry_after_s) == (
        "rate limited, cooling down",
        0,
        15.0,
    )


@respx.mock
async def test_a_zero_wait_cannot_spin_forever(make_pool: Callable[..., LLMGateway], sleeps: Sleeps) -> None:
    respx.post(GROQ_URL).mock(return_value=limited("0"))

    with pytest.raises(AllProvidersFailedError):
        await make_pool(BIG, max_wait=1000).chat(QUESTION)

    assert sleeps.delays == [0.05] * 9  # ten rounds at most


# --- settings -----------------------------------------------------------------------------------


def test_pool_entries_in_settings() -> None:
    settings = load_settings(
        LLMSettings,
        llm_providers=" Groq:openai/gpt-oss-120b , groq:qwen/qwen3.8-27b,groq, gemini",
        groq_api_key=SecretStr("g"),
        gemini_api_key=SecretStr("m"),
    )

    assert settings.llm_providers == ["groq:openai/gpt-oss-120b", "groq:qwen/qwen3.8-27b", "groq", "gemini"]
    labels = [c.label for c in settings.provider_configs()]
    # bare "groq" is GROQ_MODEL (openai/gpt-oss-120b), already in the pool: listed once
    assert labels == ["groq:openai/gpt-oss-120b", "groq:qwen/qwen3.8-27b", "gemini:gemini-flash-latest"]


def test_pool_entries_skip_providers_without_keys() -> None:
    settings = load_settings(LLMSettings, llm_providers="groq:a,gemini:b", gemini_api_key=SecretStr("m"))

    assert [c.label for c in settings.provider_configs()] == ["gemini:b"]


@pytest.mark.parametrize(
    ("value", "message"),
    [("groq:", "names no model"), ("chatgpt:gpt-5", "unknown provider"), ("groq:a,GROQ:a", "only once")],
)
def test_bad_pool_entries(value: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        LLMSettings(_env_file=None, llm_providers=value)


def test_rate_limit_settings_reach_the_gateway() -> None:
    settings = load_settings(
        LLMSettings,
        groq_api_key=SecretStr("g"),
        llm_rate_limit_max_wait_seconds=5,
        llm_rate_limit_default_cooldown_seconds=3,
    )

    gateway = LLMGateway.from_settings(settings)

    assert (gateway._max_wait, gateway._default_cooldown) == (5, 3)
