# 9. Model pools and provider-timed rate-limit waits

- **Status:** Accepted
- **Date:** 2026-12-18

## Context

Every agent runs on free tiers. On Groq's free plan each model has its own limits, a few
thousand tokens per minute and a daily cap, and one Pit Wall strategist question uses
about 10,000 tokens over four calls. In the first live run the third call got HTTP 429.
The gateway fell back to Gemini, which happened to be overloaded (503), and the question
failed. The agent then added its own fixed 20 s / 40 s retry, which made every limited
question slow even when the limit reset in seven seconds.

Two facts make this solvable without paying:

- Limits belong to the model, not the account: while `openai/gpt-oss-120b` is limited,
  `openai/gpt-oss-20b` and `qwen/qwen3.8-27b` have their own, untouched budgets.
- Providers say when to retry: `retry-after`, Groq's `x-ratelimit-reset-tokens` (for
  example `7.66s`), Gemini's `retryDelay` in the error body.

## Decision

- **Pools:** an `LLM_PROVIDERS` entry may be `provider:model`. Entries are tried in order,
  and a provider's concurrency cap is shared by its models. Plain names keep working.
- **Cooldowns per entry:** a 429 marks that entry as limited until the time the provider
  gives (a configurable default when it gives none). Limited entries are skipped without
  a request, across calls, so a burst does not hammer a model that already said no.
- **Wait for the earliest reset, within a budget:** when every entry is limited, the call
  waits for the time left on the earliest cooldown and tries the limited entries again,
  up to a total wait per call (30 s by default; 0 disables waiting). Entries that failed
  for other reasons in the same call are not retried after the wait.
- **Say when to come back:** `AllProvidersFailedError.retry_after_s` carries the earliest
  reset, so a caller (an agent's run API, a supervisor) can tell its own caller when to
  retry.

## Consequences

- With three Groq models and Gemini, a question normally finishes without waiting; when
  it does wait, it waits seconds, not a fixed minute.
- Smaller models answer when the large one is limited. Their answers may be weaker; the
  pool order says which model is preferred, and every result records the model used, so
  evals and traces show how often the fallback answered.
- Cooldowns live in one gateway instance (one process). Several replicas each learn the
  limits on their own first 429, which is acceptable at free-tier scale.
- Waiting holds a request open for up to the budget; services with tight timeouts should
  lower `LLM_RATE_LIMIT_MAX_WAIT_SECONDS`.

## Alternatives considered

- **Fixed retry in each agent:** simple, but slow, and every agent re-implements it.
- **Client-side token budgeting** (count tokens and pace requests before sending): avoids
  429s altogether, but needs each model's limits in configuration and goes stale when
  providers change them; reading the provider's own reset times stays correct.
- **Paid tiers:** out of scope; the project runs on free tiers.
