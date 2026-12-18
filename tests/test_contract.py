"""The agent contract: card, runner, HTTP router and client."""

import json

import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError

from agent_core.contract import (
    Agent,
    AgentCard,
    AgentClient,
    AgentClientError,
    AgentError,
    AgentProvider,
    AgentSkill,
    RunRequest,
    RunResult,
    execute,
)
from agent_core.contract.http import contract_router
from agent_core.observability import get_correlation_id

pytestmark = pytest.mark.anyio

CARD = AgentCard(
    name="pitwall",
    description="F1 race strategist.",
    version="1.2.3",
    provider=AgentProvider(organization="Agent Avenger"),
    skills=[
        AgentSkill(
            id="strategy.ask",
            name="Ask the strategist",
            description="Answers strategy questions.",
            examples=["Who won Monza?"],
            input_schema={"type": "object"},
        )
    ],
)


class EchoAgent:
    """Echoes the input; behaviour per input text."""

    def __init__(self) -> None:
        self.seen_correlation: str | None = None

    def card(self) -> AgentCard:
        return CARD

    async def run(self, request: RunRequest) -> RunResult:
        self.seen_correlation = get_correlation_id()
        if request.input == "busy":
            raise AgentError("llm_unavailable", "All providers are rate limited.", retryable=True)
        if request.input == "bad":
            raise AgentError("invalid_input", "Name a race.", status_code=400)
        if request.input == "crash":
            raise RuntimeError("secret internals")
        if request.input == "refuse":
            return RunResult.failed(request, "out_of_scope", "Only F1.")
        if request.input == "later":
            return RunResult.failed(request, "llm_unavailable", "Try again.", retryable=True)
        return RunResult.completed(request, f"echo: {request.input}", {"n": 1})


def ask(text: str, skill: str = "strategy.ask") -> RunRequest:
    return RunRequest(skill=skill, input=text, request_id="req-1")


# --- models -------------------------------------------------------------------------------------


def test_the_card_is_camel_case_json_like_a2a() -> None:
    data = json.loads(CARD.at("http://pitwall:8000/").model_dump_json())

    assert data["supportedInterfaces"] == [
        {"url": "http://pitwall:8000", "protocolBinding": "AGENT-AVENGER-RUN", "protocolVersion": "1.0"}
    ]
    assert data["defaultInputModes"] == ["text/plain"]
    assert data["capabilities"] == {"streaming": False, "pushNotifications": False}
    assert data["skills"][0]["inputSchema"] == {"type": "object"}
    assert AgentCard.model_validate(data) == CARD.at("http://pitwall:8000")


def test_cards_need_skills_with_clean_ids() -> None:
    with pytest.raises(ValidationError):
        AgentCard(name="x", description="x", version="1", skills=[])
    with pytest.raises(ValidationError):
        AgentSkill(id="Has Spaces", name="x", description="x")
    assert CARD.skill("strategy.ask") is CARD.skills[0]
    assert CARD.skill("nope") is None


def test_run_requests_reject_typos_and_get_an_id() -> None:
    with pytest.raises(ValidationError):
        RunRequest.model_validate({"skill": "strategy.ask", "input": "x", "inptu": "typo"})
    with pytest.raises(ValidationError):
        RunRequest(skill="strategy.ask", input="")
    with pytest.raises(ValidationError):
        RunRequest(skill="strategy.ask", input="x", request_id="has spaces")
    assert len(RunRequest(skill="strategy.ask", input="x").request_id) == 32


def test_echo_agent_meets_the_protocol() -> None:
    assert isinstance(EchoAgent(), Agent)


# --- runner -------------------------------------------------------------------------------------


async def test_a_completed_run_is_stamped_and_correlated() -> None:
    agent = EchoAgent()

    result, status = await execute(agent, ask("hello"))

    assert status == 200
    assert result.status == "completed"
    assert result.output == "echo: hello"
    assert result.data == {"n": 1}
    assert result.agent == "pitwall/1.2.3"
    assert result.request_id == "req-1"
    assert result.duration_ms >= 0
    assert agent.seen_correlation == "req-1"
    assert get_correlation_id() != "req-1"  # restored after the run


@pytest.mark.parametrize(
    ("text", "status", "code", "retryable"),
    [
        ("busy", 503, "llm_unavailable", True),
        ("bad", 400, "invalid_input", False),
        ("crash", 500, "internal", False),
        ("refuse", 422, "out_of_scope", False),
        ("later", 503, "llm_unavailable", True),
    ],
)
async def test_failures_become_failed_results(text: str, status: int, code: str, retryable: bool) -> None:
    result, http_status = await execute(EchoAgent(), ask(text))

    assert http_status == status
    assert result.status == "failed"
    assert result.error is not None
    assert (result.error.code, result.error.retryable) == (code, retryable)
    assert "secret internals" not in result.model_dump_json()


async def test_an_unknown_skill_is_refused_before_the_agent_runs() -> None:
    agent = EchoAgent()

    result, status = await execute(agent, ask("hello", skill="lap.chart"))

    assert status == 404
    assert result.error is not None
    assert result.error.message == "No skill 'lap.chart'; try: strategy.ask"
    assert agent.seen_correlation is None


async def test_a_result_for_another_request_id_is_corrected() -> None:
    class Sloppy(EchoAgent):
        async def run(self, request: RunRequest) -> RunResult:
            return RunResult(request_id="wrong", skill=request.skill, status="completed", output="ok")

    result, _ = await execute(Sloppy(), ask("x"))

    assert result.request_id == "req-1"


# --- HTTP router and client ----------------------------------------------------------------------


def client_for(agent: Agent, **router: str) -> AgentClient:
    app = FastAPI()
    app.include_router(contract_router(agent, **router))
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://pitwall.test")
    return AgentClient("http://pitwall.test", http=http)


async def test_the_card_is_served_with_this_services_url() -> None:
    card = await client_for(EchoAgent()).card()

    assert card.name == "pitwall"
    assert card.supported_interfaces[0].url == "http://pitwall.test"


async def test_a_public_url_overrides_the_request_url() -> None:
    card = await client_for(EchoAgent(), public_url="https://pitwall.run.app/").card()

    assert card.supported_interfaces[0].url == "https://pitwall.run.app"


async def test_runs_over_http_return_results_failures_included() -> None:
    client = client_for(EchoAgent())

    done = await client.run(ask("hello"))
    unknown = await client.run(ask("hello", skill="lap.chart"))
    busy = await client.run(ask("busy"))

    assert (done.status, done.output) == ("completed", "echo: hello")
    assert unknown.error is not None
    assert unknown.error.code == "unknown_skill"
    assert busy.error is not None
    assert busy.error.retryable


async def test_status_codes_mirror_the_result() -> None:
    app = FastAPI()
    app.include_router(contract_router(EchoAgent()))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as http:
        codes = [
            (await http.post("/v1/run", json={"skill": "strategy.ask", "input": text})).status_code
            for text in ["hello", "busy", "crash"]
        ]
        invalid = await http.post("/v1/run", json={"skill": "strategy.ask"})

    assert codes == [200, 503, 500]
    assert invalid.status_code == 422


async def test_answers_that_are_not_the_contract_raise() -> None:
    app = FastAPI()
    app.include_router(contract_router(EchoAgent()))
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")
    client = AgentClient("http://t", http=http)

    with pytest.raises(AgentClientError, match="HTTP 422 without a valid RunResult"):
        await client.run(RunRequest.model_construct(skill="strategy.ask", input="", request_id="r", data={}))


async def test_an_unreachable_agent_raises() -> None:
    async with AgentClient("http://127.0.0.1:9", timeout_s=2) as client:
        with pytest.raises(AgentClientError, match=r"GET /\.well-known/agent-card\.json failed"):
            await client.card()
