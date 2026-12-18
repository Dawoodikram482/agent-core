# 8. The agent contract: an A2A-shaped card and a simple run API

- **Status:** Accepted
- **Date:** 2026-12-18

## Context

The Agent Avenger Project will put a supervisor on top of several sub-agents: Pit Wall
first, Tip of My Tongue next. The supervisor must find out what each agent can do and call
it, without code written for each one. The project design (ADR 009 there) commits every
agent to a shared contract, an `AgentCard` and a `run` API, implemented in agent-core so
every agent gets the same code.

The Agent2Agent (A2A) protocol defines an Agent Card served at
`/.well-known/agent-card.json` and a full JSON-RPC, gRPC and REST transport with tasks,
streaming, push notifications and security schemes. Registries and tools increasingly read
A2A cards.

## Decision

- **The card follows A2A's Agent Card shape**: camelCase JSON at the A2A well-known path,
  with `name`, `description`, `version`, `supportedInterfaces`, `capabilities`, default
  modes and `skills` (`id`, `name`, `description`, `tags`, `examples`, modes), plus an
  optional `inputSchema` per skill for structured input.
- **The run API is our own, and says so.** One synchronous `POST /v1/run` taking a
  `RunRequest` (skill, input text, optional data, request id, parent request id) and
  returning a `RunResult` (status, output text, data, error with code and `retryable`,
  agent, duration). The card names it `protocolBinding: "AGENT-AVENGER-RUN"`, version
  `1.0`, instead of claiming an A2A transport it does not implement.
- **Failures are results.** Every answer to `/v1/run` is a `RunResult`; the HTTP status
  mirrors it (200, 404 unknown skill, 422 reported failure, 503 retryable, 500 crash). A
  supervisor reads one shape and decides on `retryable`, not on parsing error pages.
- **The request id is the correlation id**, and `parent_request_id` joins a sub-agent's
  run to the supervisor's in logs and traces.
- **Transport-independent core.** `execute(agent, request)` holds the rules; the FastAPI
  router (optional `http` extra) and in-process calls both use it. agent-core stays a
  library (ADR 3): it provides the router, the agent's service mounts it.

## Consequences

- Any agent is two endpoints away from being supervised, and a supervisor needs only
  `AgentClient`.
- The card is readable by A2A tooling, but an A2A client cannot *call* our agents until an
  A2A binding exists. Adding one later is an extra interface on the card and an adapter
  over `execute`; `RunRequest` and `RunResult` map onto A2A's message and task.
- Synchronous runs suit answers that take seconds. Long jobs (a full race debrief) may
  need A2A-style tasks with polling or streaming; that is for the supervisor design (PW-32).
- `RunRequest` rejects unknown fields, so a caller's typo fails loudly; adding a field is a
  minor version, removing or renaming one a major version of the run API.

## Alternatives considered

- **Full A2A now** (the a2a-sdk server): interoperable from day one, but brings JSON-RPC,
  task lifecycles and streaming before anything needs them, for one agent with one caller.
- **Our own card shape**: simpler, but would have to be translated for every registry
  and tool that already reads A2A cards.
- **MCP as the agent interface**: MCP connects a model to tools; Pit Wall's tools are
  already MCP. An agent that plans, loops and answers is a peer, which is A2A's ground,
  not MCP's.
