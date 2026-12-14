# 6. Response cache, cost estimates and Langfuse generations

- **Status:** Accepted
- **Date:** 2026-12-14

## Context

Development of the agents sends the same prompts again and again (tests by hand, evals,
debugging), which burns the free tiers' daily quotas. Once paid models are used (for example
Gemini through Vertex AI on the Google Cloud credits), we also need to see what each feature
costs. PW-8 asks for an optional cache, logged hits and misses, and token usage and cost per
call, sent to Langfuse.

## Decision

- **Disk cache inside the gateway.** The key is a SHA-256 of the provider, model and the whole
  request (messages and every parameter), so any change is a miss. Before calling anything,
  the gateway looks for a cached reply from each provider in fallback order. Replies from a
  fallback provider are cached too. Entries never expire.
- **On only in development by default** (`LLM_CACHE=auto`), because in production a cached
  reply to a non-deterministic prompt would hide real behaviour. `use_cache=False` skips it
  for one call.
- **Cost from configuration.** `LLM_PRICES` holds dollars per million tokens per model; models
  without a price cost 0, which is correct for free tiers. Cached answers cost 0.
- **Every answered call becomes a Langfuse generation** (model, usage, cost, name, provider,
  cached, latency, correlation id) through a small `GenerationRecorder` interface. Message
  content is included by default (Pit Wall works on public F1 data) and can be switched off.
  A recording failure is logged and never fails the call.

## Alternatives considered

- **An HTTP caching proxy (e.g. a LiteLLM proxy):** another service to run and host, for a
  feature only development needs.
- **Langfuse's OpenAI integration:** it wraps the OpenAI SDK, which the gateway deliberately
  does not use (ADR 5).
- **Prices fetched from the providers:** none of them publish a stable pricing API.

## Consequences

- Repeated development runs cost no quota and return instantly; `cached` on the result and
  the logs make it obvious when an answer did not come from the model.
- Prices must be kept up to date by hand in configuration.
- The cache folder can grow; it is safe to delete at any time.
