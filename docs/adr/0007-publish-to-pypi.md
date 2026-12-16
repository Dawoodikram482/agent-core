# 7. Publish to PyPI as agent-avenger-core

- **Status:** Accepted
- **Date:** 2026-12-16

## Context

Until now services installed agent-core from a Git tag. That works with uv, but PyPI refuses
packages whose dependencies point at a Git URL, so pitwall-mcp cannot be published to PyPI
(PW-13) while it depends on agent-core that way. Publishing agent-core itself also lets
anyone `pip install` it, which matters for a portfolio.

The name `agent-core` is free on PyPI but generic: easy to confuse, and likely to be taken by
someone else for unrelated code later.

## Decision

- Publish as **agent-avenger-core**; keep the import name `agent_core`
  (`[tool.uv.build-backend] module-name`). Code using the library does not change.
- Publish from the existing release workflow: when a merge to main creates a new tag, build
  the sdist and wheel, `twine check --strict` them, install the wheel into an empty
  environment and import it, attach the files to the GitHub release, then upload to PyPI.
- Upload with **trusted publishing** (OpenID Connect): PyPI trusts `release.yml` in this
  repository running in the `pypi` environment. No API token exists to leak or rotate.
- The same build-and-install check runs on every pull request (`package.yml`), so packaging
  mistakes show up in review, not at release time.

## Alternatives considered

- **Keep Git-tag installs only:** blocks publishing anything that depends on agent-core.
- **API token in a repository secret:** works, but a long-lived secret to protect and rotate.
- **Publish on a manual workflow run:** one more step to forget; releases are already
  automatic on merge.

## Consequences

- Dependents change their dependency name from `agent-core` to `agent-avenger-core` when they
  upgrade past v0.3.0.
- A PyPI version can never be uploaded twice, even after deletion, so a bad release is fixed
  with a new version, never by re-publishing.
- The first release needs a one-time "pending publisher" on pypi.org (see the PR).
