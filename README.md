# agent-core

[![CI](https://github.com/Dawoodikram482/agent-core/actions/workflows/ci.yml/badge.svg)](https://github.com/Dawoodikram482/agent-core/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/agent-avenger-core)](https://pypi.org/project/agent-avenger-core/)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![mypy strict](https://img.shields.io/badge/mypy-strict-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

The shared foundation for every agent in the [Agent Avenger Project](https://github.com/Dawoodikram482/agent-avenger),
starting with Pit Wall, an AI race strategist for Formula 1. Every service installs it so
they are configured, logged and traced the same way.

| Feature | What you get |
| --- | --- |
| **Settings** | Typed settings from environment variables and `.env`, secrets as `SecretStr`, a clear error listing every missing or invalid value |
| **Logging** | structlog: JSON in production, readable console output in development, standard-library logs in the same format |
| **Correlation IDs** | One ID per request or run on every log line, safe across async tasks |
| **Secret masking** | API keys, tokens, passwords and `SecretStr` values masked before anything is written |
| **Tracing** | Langfuse when its keys are set; a no-op otherwise, so every service runs without it |
| **LLM gateway** | One async client for Groq, Gemini and OpenRouter with automatic fallback, retries and validated JSON replies |

## Install

agent-core is published on PyPI as **agent-avenger-core**; you import it as `agent_core`.

```bash
uv add agent-avenger-core            # or: pip install agent-avenger-core

# with Langfuse tracing support
uv add "agent-avenger-core[langfuse]"

# with the agent contract's FastAPI router (for agents that serve it)
uv add "agent-avenger-core[http]"
```

Each release is also a Git tag (`v0.6.0`) with the wheel attached to its
[GitHub release](https://github.com/Dawoodikram482/agent-core/releases).

## Use it

Declare the service's settings by extending `AgentSettings`, then call `bootstrap` once at startup:

```python
from pydantic import SecretStr

from agent_core import AgentSettings, bootstrap, correlation_scope, get_logger


class IngestSettings(AgentSettings):
    database_url: SecretStr  # required: startup fails clearly if DATABASE_URL is missing
    batch_size: int = 500  # optional, from BATCH_SIZE


settings, tracing = bootstrap(IngestSettings)  # settings + logging + tracing
log = get_logger(__name__)

with correlation_scope():  # new ID for this run
    log.info("session loaded", session_key=9161, rows=1234, api_key="gsk_...")
```

Console output in development (secrets masked, correlation ID added):

```text
2026-10-12T11:51:02Z [info] session loaded [pitwall.loader] api_key=********** correlation_id=3f2a... rows=1234 service=pitwall-ingest session_key=9161
```

The same line in production, as JSON:

```json
{"event": "session loaded", "level": "info", "logger": "pitwall.loader", "timestamp": "2026-10-12T11:51:02Z",
 "service": "pitwall-ingest", "env": "production", "correlation_id": "3f2a...", "session_key": 9161,
 "rows": 1234, "api_key": "**********"}
```

A missing value stops the service before it does anything, naming the variable but never the values:

```text
agent_core.settings.SettingsError: Invalid settings for IngestSettings:
  - DATABASE_URL: missing; set it in the environment or in .env
```

Call `tracing.shutdown()` when the process exits so buffered traces are sent.

Group work into one trace with `tracing.span(...)`: LLM calls and nested spans made inside
it become its children, `tags` and `session_id` apply to the whole trace, and `score`
attaches a score to it. With tracing off it does nothing, so there is no branching:

```python
with tracing.span("eval q01", as_type="agent", input=question, tags=["eval"], session_id=run_id) as span:
    answer = await strategist.ask(question)  # its LLM calls land inside this trace
    with tracing.span("get_results", as_type="tool", input=arguments) as tool:
        tool.update(output=result)
    span.score("correctness", 1.0)
    print(span.url)  # a link to the trace, or None
```

## LLM gateway

`LLMGateway` sends OpenAI-compatible chat requests to the providers in `LLM_PROVIDERS`,
in order, and returns the same `ChatResult` whichever one answered.

```python
from pydantic import BaseModel

from agent_core import LLMGateway, LLMSettings, bootstrap


class Winner(BaseModel):
    driver: str
    team: str


settings, tracing = bootstrap(LLMSettings)  # or your own subclass of LLMSettings

async with LLMGateway.from_settings(settings, tracing=tracing) as llm:
    result = await llm.chat(
        [{"role": "user", "content": "Who won the 2026 Singapore GP?"}],
        name="strategist.answer",  # how the call is named in traces
    )
    print(result.text, result.provider, result.usage.total_tokens, result.cost_usd, result.cached)

    reply = await llm.chat_json([{"role": "user", "content": "Who won? Answer as JSON."}], Winner)
    print(reply.data.driver)  # validated Winner instance
```

How failures are handled:

| What happens | What the gateway does |
| --- | --- |
| HTTP 429 (rate limited) | Tries the next pool entry straight away, and skips the limited one until its limit resets (see below) |
| Timeout, connection error, HTTP 5xx, malformed reply | Retries with exponential backoff and jitter (`LLM_MAX_ATTEMPTS`), then the next provider |
| HTTP 400 for the model's own output (Groq `tool_use_failed`, `json_validate_failed`) | One immediate retry on the same model (these come and go), then the next model |
| Other HTTP 4xx (bad request, bad key, unknown model) | Raises `LLMRequestError`: no retry, no fallback |
| Empty answer cut off by `max_tokens` (a reasoning model spent the limit thinking) | Raises `OutputTruncatedError`: no retry, no fallback; raise `max_tokens` or leave it unset |
| Every entry rate limited | Waits for the earliest reset, up to `LLM_RATE_LIMIT_MAX_WAIT_SECONDS` per call, then tries again |
| Every entry failed | Raises `AllProvidersFailedError`, listing what happened at each, with `retry_after_s` when a limit resets later |
| `chat_json` reply does not match the schema | Shows the model the errors and asks once more, then raises `InvalidJSONResponseError` |

### Model pools and rate limits

Free tiers limit each model separately: on Groq, each model has its own tokens per
minute. An entry in `LLM_PROVIDERS` can name a model, so one provider can contribute
several models to the pool:

```bash
LLM_PROVIDERS=groq:openai/gpt-oss-120b,groq:openai/gpt-oss-20b,groq:qwen/qwen3.8-27b,gemini
```

Plain provider names (`groq,gemini`) still work and use `<PROVIDER>_MODEL`.

- **A 429 starts a cooldown for that model only.** Its length comes from the provider:
  the `retry-after` header, Groq's `x-ratelimit-reset-tokens` / `-requests`, or Gemini's
  `retryDelay`. When a provider does not say, the gateway waits
  `LLM_RATE_LIMIT_DEFAULT_COOLDOWN_SECONDS`. Cooling entries are skipped without a request,
  across calls.
- **When every entry is limited, the call waits** for the earliest reset (the time left,
  not a fixed delay) and tries the rate-limited entries again. Entries that failed for
  other reasons (timeouts, 5xx) are not retried in the same call. The total wait per call is
  capped at `LLM_RATE_LIMIT_MAX_WAIT_SECONDS`; `0` never waits.
- `gateway.pool` lists the entries and `gateway.cooling_down()` shows which are limited, and
  for how long.

### Response cache, cost and traces

- **Response cache:** in development, a reply is stored on disk (`LLM_CACHE_DIR`) under a key
  made of the provider, model, messages and every parameter, and the same request is then
  answered from disk without spending quota. `result.cached` says which answers came from
  the cache. `LLM_CACHE=on|off|auto` (auto: on only when `ENVIRONMENT=development`); pass
  `use_cache=False` to skip it for one call. Delete the folder to start over.
- **Cost:** every result carries `cost_usd`, estimated from `LLM_PRICES` (US dollars per
  million tokens, by model). Models without a price cost 0, which is right for free tiers.
- **Traces:** with Langfuse keys set, pass `tracing` to `from_settings` and every answered call,
  cached or not, is recorded in Langfuse as a generation with model, token usage, cost, the
  call's `name`, provider, latency and correlation id. `LLM_TRACE_CONTENT=false` leaves the
  messages and reply out. A tracing failure is logged and never breaks the call.
- **Logs:** each call logs `llm call succeeded` with tokens, cost, `cached` and latency, plus
  `llm cache hit` or `llm cache miss` when the cache is on.

Each provider has a concurrency cap (`GROQ_MAX_CONCURRENCY` and so on), so a burst of calls
stays within its free tier. Check your keys and model names against the real providers with
`uv run python examples/smoke.py` (uses a few hundred tokens).

## Agent contract

Every Agent Avenger agent serves the same two endpoints, so a supervisor can discover any
sub-agent and call it the same way:

```text
GET  /.well-known/agent-card.json   AgentCard: name, version, skills, where to call it
POST /v1/run                        RunRequest -> RunResult
```

An agent implements the `Agent` protocol (a `card()` and an async `run()`) and mounts the
router:

```python
from agent_core.contract import AgentCard, AgentSkill, RunRequest, RunResult
from agent_core.contract.http import contract_router  # needs the http extra


class Echo:
    def card(self) -> AgentCard:
        skill = AgentSkill(id="echo", name="Echo", description="Repeats the input.")
        return AgentCard(name="echo", description="Echoes.", version="1.0.0", skills=[skill])

    async def run(self, request: RunRequest) -> RunResult:
        return RunResult.completed(request, request.input)


app.include_router(contract_router(Echo()))
```

A caller uses `AgentClient`:

```python
from agent_core.contract import AgentClient, RunRequest

async with AgentClient("http://127.0.0.1:8000") as agent:
    card = await agent.card()
    result = await agent.run(RunRequest(skill="echo", input="hello"))
```

- **The card follows A2A's Agent Card** (camelCase JSON at the A2A well-known path), so
  A2A-aware tools and registries can read it. **The run API is this project's own**: one
  synchronous JSON call, named on the card as `protocolBinding: "AGENT-AVENGER-RUN"` rather
  than claiming A2A transport. ADR 8 explains why.
- **Every `/v1/run` answer is a `RunResult`**, failures included: `status`, `output`,
  `data`, and `error` (`code`, `message`, `retryable`). The HTTP status mirrors it: 200
  completed, 404 unknown skill, 422 a failure the agent reported, 503 retryable, 500 crash.
  Crash details are logged, never returned.
- **The request id is the correlation id** for the run, so its logs and traces carry it;
  `parent_request_id` links a sub-agent's run to the supervisor's.
- `execute(agent, request)` runs the same checks in one process, without HTTP.

## Configuration

Every service built on agent-core reads these. Copy `.env.example` to `.env` for local runs.

| Variable | Default | Meaning |
| --- | --- | --- |
| `SERVICE_NAME` | `agent` | Name on every log line and trace |
| `ENVIRONMENT` | `development` | `development`, `test` or `production` |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL` |
| `LOG_FORMAT` | `auto` | `json`, `console`, or `auto` (console in development, JSON elsewhere) |
| `LANGFUSE_PUBLIC_KEY` | (none) | Langfuse public key; tracing is on only when both keys are set |
| `LANGFUSE_SECRET_KEY` | (none) | Langfuse secret key |
| `LANGFUSE_BASE_URL` | `https://cloud.langfuse.com` | Langfuse server, cloud or self-hosted |

LLM gateway settings (`LLMSettings`):

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDERS` | `groq,gemini` | Pool entries in fallback order: `groq`, `gemini`, `openrouter`, or `provider:model` |
| `GROQ_API_KEY` / `GEMINI_API_KEY` / `OPENROUTER_API_KEY` | (none) | A provider is used only when its key is set |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Model per provider; check the provider's console for current names |
| `GEMINI_MODEL` | `gemini-flash-latest` | |
| `OPENROUTER_MODEL` | `meta-llama/llama-3.3-70b-instruct:free` | |
| `<NAME>_BASE_URL` | provider's OpenAI-compatible URL | Override for proxies or tests |
| `<NAME>_MAX_CONCURRENCY` | 4 (OpenRouter 2) | Simultaneous requests per provider |
| `LLM_TIMEOUT_SECONDS` | `30` | Timeout per request |
| `LLM_MAX_ATTEMPTS` | `3` | Requests per provider before falling back |
| `LLM_BACKOFF_BASE_SECONDS` / `LLM_BACKOFF_MAX_SECONDS` | `0.5` / `8` | Backoff range between retries |
| `LLM_RATE_LIMIT_MAX_WAIT_SECONDS` | `30` | Most a call waits in total when every entry is rate limited; `0` never waits |
| `LLM_RATE_LIMIT_DEFAULT_COOLDOWN_SECONDS` | `10` | How long to skip a model after a 429 that does not say when to retry |
| `LLM_CACHE` | `auto` | Response cache: `on`, `off`, or `auto` (on only in development) |
| `LLM_CACHE_DIR` | `.cache/llm` | Where cached replies are stored |
| `LLM_PRICES` | `{}` | JSON prices per million tokens, e.g. `{"gemini-2.5-flash": {"input": 0.3, "output": 2.5}}` |
| `LLM_TRACE_CONTENT` | `true` | Send messages and replies to Langfuse with each generation |

Environment variables win over `.env`. Names are case-insensitive.

## API

| Name | Purpose |
| --- | --- |
| `AgentSettings` | Base class for a service's settings |
| `load_settings(cls, **overrides)` | Load settings; raises `SettingsError` listing every problem |
| `bootstrap(cls)` | Load settings, configure logging and tracing; returns `(settings, tracing)` |
| `configure_logging(settings, stream=None)` | Set up structlog and standard logging (safe to call twice) |
| `get_logger(name=None, **values)` | A structured logger, optionally with bound values |
| `correlation_scope(id=None)` | Context manager: use an ID inside a block, then restore the previous one |
| `bind_correlation_id(id=None)` / `get_correlation_id()` | Set or read the current ID |
| `configure_tracing(settings)` | Start Langfuse if configured; returns a `Tracing` handle |
| `Tracing.flush()` / `Tracing.shutdown()` | Send buffered traces / stop tracing at exit |
| `Tracing.span(name, as_type=, input=, metadata=, tags=, session_id=)` | A span grouping work into one trace; yields a `Span` (`update`, `score`, `trace_id`, `url`), a no-op when tracing is off |
| `LLMSettings` | Agent settings plus LLM providers and retry policy |
| `LLMGateway.from_settings(settings)` | Gateway over the configured providers (use with `async with`) |
| `LLMGateway.chat(messages, ...)` | One chat call with fallback; returns `ChatResult` |
| `LLMGateway.chat_json(messages, Model, ...)` | Validated structured reply; returns `JsonChatResult` |
| `contract.Agent` | Protocol every agent implements: `card()` and async `run(RunRequest)` |
| `contract.AgentCard`, `AgentSkill` | The discovery document (A2A Agent Card shape) |
| `contract.RunRequest`, `RunResult`, `RunError` | The run API's request and result |
| `contract.AgentError(code, message, retryable=...)` | Raise from `run` to fail with a named reason |
| `contract.execute(agent, request)` | Run in one process; returns `(RunResult, http_status)` |
| `contract.http.contract_router(agent, public_url=None)` | FastAPI router for the two endpoints (`http` extra) |
| `contract.AgentClient(base_url)` | Call an agent over HTTP: `card()`, `run(request)` |

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync              # install everything, including Langfuse for the tests
uv run poe hooks     # install the git pre-commit hooks
uv run poe check     # lint, mypy --strict and tests (fails below 80% coverage)
```

Releases are automatic: bump `version` in `pyproject.toml` and add a matching section to
`CHANGELOG.md` in the same pull request. Merging it tags `v<version>`, publishes the release
notes, builds and verifies the package and publishes it to PyPI through trusted publishing
(no token stored; see [ADR 7](https://github.com/Dawoodikram482/agent-core/blob/main/docs/adr/0007-publish-to-pypi.md)).
Every pull request also builds the package and installs it into an empty environment.

Run `uv run poe` for all tasks.

## Project layout

```text
src/agent_core/
├── settings.py              AgentSettings, load_settings, SettingsError
├── bootstrap.py             bootstrap(): settings + logging + tracing in one call
└── observability/
    ├── logging.py           configure_logging, get_logger, secret masking
    ├── context.py           correlation IDs
    └── tracing.py           configure_tracing, Tracing, Span
├── contract/
│   ├── models.py            AgentCard, AgentSkill, RunRequest, RunResult, RunError
│   ├── agent.py             Agent protocol, AgentError
│   ├── runner.py            execute(): skill check, correlation id, timing, errors
│   ├── http.py              contract_router (FastAPI, http extra)
│   └── client.py            AgentClient
└── llm/
    ├── gateway.py           LLMGateway, RetryPolicy: fallback, retries, chat_json
    ├── settings.py          LLMSettings, ProviderConfig
    ├── models.py            ChatMessage, ChatResult, TokenUsage, JsonChatResult
    ├── cache.py             ResponseCache: replies on disk, keyed by the whole request
    ├── cost.py              ModelPrice, estimate_cost
    ├── recording.py         LangfuseRecorder: every call as a Langfuse generation
    └── errors.py            LLMRequestError, OutputTruncatedError, ...
examples/smoke.py            manual check against the real providers
.github/workflows/           ci.yml, package.yml (build and verify), release.yml (tag and publish)
tests/                       one test module per source module
docs/adr/                    architecture decision records
```

## Design decisions

- [ADR 1: Record architecture decisions](https://github.com/Dawoodikram482/agent-core/blob/main/docs/adr/0001-record-architecture-decisions.md)
- [ADR 2: Use poethepoet as the task runner](https://github.com/Dawoodikram482/agent-core/blob/main/docs/adr/0002-poethepoet-task-runner.md)
- [ADR 3: agent-core is a library, not a service](https://github.com/Dawoodikram482/agent-core/blob/main/docs/adr/0003-agent-core-is-a-library.md)
- [ADR 4: Settings, logging and tracing stack](https://github.com/Dawoodikram482/agent-core/blob/main/docs/adr/0004-settings-logging-and-tracing.md)
- [ADR 5: LLM gateway with provider fallback](https://github.com/Dawoodikram482/agent-core/blob/main/docs/adr/0005-llm-gateway.md)
- [ADR 6: Response cache, cost estimates and Langfuse generations](https://github.com/Dawoodikram482/agent-core/blob/main/docs/adr/0006-llm-cache-cost-and-generations.md)
- [ADR 7: Publish to PyPI as agent-avenger-core](https://github.com/Dawoodikram482/agent-core/blob/main/docs/adr/0007-publish-to-pypi.md)
- [ADR 8: The agent contract: an A2A-shaped card and a simple run API](https://github.com/Dawoodikram482/agent-core/blob/main/docs/adr/0008-agent-contract.md)
- [ADR 9: Model pools and provider-timed rate-limit waits](https://github.com/Dawoodikram482/agent-core/blob/main/docs/adr/0009-model-pools-and-rate-limit-waits.md)

## License

[MIT](https://github.com/Dawoodikram482/agent-core/blob/main/LICENSE)
