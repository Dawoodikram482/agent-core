# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [0.7.0] - 2026-12-30

### Added

- `TokenUsage.cached_prompt_tokens` and `uncached_prompt_tokens`: the part of a call's
  prompt the provider served from its prompt cache (`usage.prompt_tokens_details.cached_tokens`).
  Groq does not count cached tokens against its rate limits, so this shows how far the
  free daily quota really goes. Langfuse generations get it as `input_cached_tokens`.
- `Tracing.span(...)`: groups work into one trace (an agent run, an eval question). LLM
  calls and nested spans made inside it are its children; `tags` and `session_id` apply to
  the whole trace; `Span.score` attaches a score to it, `Span.url` links to it, and an
  exception marks it as an error. With tracing off it does nothing.

## [0.6.2] - 2026-12-25

### Fixed

- A reply the provider refuses (`tool_use_failed`, `json_validate_failed`) is now retried
  once on the same model, straight away, before falling back. 0.6.1 moved on at once on the
  idea that the same model would fail the same way; in practice these failures come and go
  (gpt-oss on Groq fails roughly one call in ten, even in strict structured-output mode), and
  in the first real debrief run both gpt-oss models were refused once each while Gemini was
  overloaded (503), so the whole call failed. With one retry each, a passing failure no
  longer costs the model.

## [0.6.1] - 2026-12-25

### Fixed

- A 400 that rejects what the model generated, not what was sent, now falls back to the
  next model instead of failing the call. Groq answers this way when a model calls a tool
  nobody offered (`tool_use_failed`, seen with `openai/gpt-oss-20b` in JSON mode: "Tool
  choice is none, but model called a tool") or writes JSON that does not parse
  (`json_validate_failed`). Before, one such reply ended the whole call with
  `LLMRequestError`, even with other models in the pool. The same model is not retried: at
  the same temperature it tends to fail the same way. Other 400s still raise at once.

## [0.6.0] - 2026-12-18

### Added

- Model pools (PW-33): an `LLM_PROVIDERS` entry can be `provider:model`, so one provider
  contributes several models, each with its own free-tier limit:
  `groq:openai/gpt-oss-120b,groq:openai/gpt-oss-20b,gemini`. Plain names still work.
- Rate-limit cooldowns: after a 429, that model is skipped until its limit resets, timed
  from `retry-after`, Groq's `x-ratelimit-reset-*` headers or Gemini's `retryDelay`
  (`LLM_RATE_LIMIT_DEFAULT_COOLDOWN_SECONDS` when the provider does not say).
- When every entry is rate limited, a call waits for the earliest reset and tries again,
  up to `LLM_RATE_LIMIT_MAX_WAIT_SECONDS` (30) in total.
- `ProviderFailure.retry_after_s`, `AllProvidersFailedError.retry_after_s`,
  `ProviderConfig.label`, `LLMGateway.pool` and `LLMGateway.cooling_down()`.
- ADR 9.

### Changed

- Failures and gateway logs name entries as `provider:model` (`groq:openai/gpt-oss-120b`).
- After a wait, entries that failed in the same call for other reasons (timeouts, 5xx)
  are not retried.

## [0.5.0] - 2026-12-18

### Added

- The agent contract (PW-22), `agent_core.contract`: every agent serves an `AgentCard`
  (A2A Agent Card shape, at `/.well-known/agent-card.json`) and a run API
  (`POST /v1/run`, `RunRequest` -> `RunResult`), so a supervisor can discover and call any
  sub-agent the same way.
  - `Agent` protocol, `AgentError`, and `execute()` for in-process runs: skill check, the
    request id as correlation id, timing, and failures as results with stable codes.
  - `contract.http.contract_router`: the FastAPI router, in the new `http` extra.
  - `AgentClient`: discover and run an agent over HTTP.
- ADR 8.

## [0.4.0] - 2026-12-16

### Changed

- Published on PyPI as **agent-avenger-core** (PW-13): `uv add agent-avenger-core`. The
  import name is still `agent_core`. Services that installed `agent-core` from a Git tag
  switch the dependency name to `agent-avenger-core`.
- `agent_core.__version__` reads the installed `agent-avenger-core` version
  (`agent_core.DISTRIBUTION`); before, a renamed install would have reported 0.0.0.

### Added

- Releases build the sdist and wheel, check them, install the wheel into an empty
  environment, attach the files to the GitHub release and publish them to PyPI with
  trusted publishing (no API token).
- Every pull request runs the same package build and install check.
- PyPI metadata: project links, classifiers, `Typing :: Typed`.
- ADR 7.

## [0.3.0] - 2026-12-14

### Added

- Response cache (PW-8): replies stored on disk under a key of provider, model and the whole
  request; on by default only in development (`LLM_CACHE`, `LLM_CACHE_DIR`); `use_cache=False`
  skips it per call. Hits and misses are logged.
- Cost estimates: `ChatResult.cost_usd` from `LLM_PRICES` (free tiers cost 0).
- Langfuse generations: `LLMGateway.from_settings(settings, tracing=...)` records every
  answered call with model, token usage, cost, name, provider, cache flag, latency and
  correlation id; `LLM_TRACE_CONTENT` controls whether messages are included.
- `chat(..., name=...)` names a call in traces and logs; `ChatResult.cached`.
- ADR 6.

### Changed

- `examples/smoke.py` records its structured call in Langfuse when keys are set and always
  bypasses the cache.

## [0.2.1] - 2026-10-12

### Fixed

- Default `GROQ_MODEL` is now `openai/gpt-oss-120b`; Groq retired `llama-3.3-70b-versatile`
  on 16 August 2026.
- An empty reply cut off by `max_tokens` (a reasoning model that spent the whole limit
  thinking) now raises `OutputTruncatedError` straight away instead of being retried as a
  malformed reply.
- `examples/smoke.py` allows 512 tokens, enough for reasoning models.

## [0.2.0] - 2026-10-12

### Added

- `LLMGateway`: async chat over OpenAI-compatible providers with ordered fallback
  (default Groq, then Gemini), returning a typed `ChatResult` with text, provider, model,
  token usage, latency and attempt count (PW-3).
- Retry policy: 429 falls back immediately; timeouts, connection errors, 5xx and malformed
  replies retry with exponential backoff and full jitter; other 4xx raise `LLMRequestError` (PW-3).
- `AllProvidersFailedError` listing each provider's failure (PW-3).
- `chat_json`: replies validated against a Pydantic model, with one retry on invalid JSON (PW-3).
- `LLMSettings`: provider order, models, URLs, concurrency caps and retry policy from the environment (PW-3).
- `examples/smoke.py`: manual check against the real providers (PW-3).
- Release workflow: merging a new version to main tags it and publishes release notes from this file.

### Changed

- CI runs on Linux for pull requests and on Linux and Windows for pushes to main.

## [0.1.0] - 2026-10-12

### Added

- `AgentSettings` and `load_settings`: typed settings from environment variables and `.env`,
  secrets as `SecretStr`, and a `SettingsError` that names every missing or invalid variable (PW-2).
- `configure_logging` and `get_logger`: structlog with JSON or console output, standard-library
  logs in the same format, and masking of secret values and secret-looking keys (PW-2).
- Correlation IDs: `correlation_scope`, `bind_correlation_id`, `get_correlation_id` (PW-2).
- `configure_tracing` and `Tracing`: optional Langfuse tracing via the `langfuse` extra (PW-2).
- `bootstrap`: settings, logging and tracing in one call (PW-2).
- Project created from python-service-template and trimmed to a library (ADR 3).
