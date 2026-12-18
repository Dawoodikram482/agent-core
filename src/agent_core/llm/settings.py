"""Settings for the LLM gateway: which providers, in which order, with which models.

Every provider speaks the OpenAI-compatible chat completions API. A provider is used
only when its API key is set, so a service with just a Groq key simply runs on Groq.

``LLM_PROVIDERS`` lists entries in fallback order. An entry is a provider (``groq``, using
``GROQ_MODEL``) or a provider and a model (``groq:openai/gpt-oss-20b``). Free tiers limit
each model separately, so several models of one provider form a pool:
``groq:openai/gpt-oss-120b,groq:openai/gpt-oss-20b,gemini`` uses the second model while the
first is rate limited.
"""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr, field_validator
from pydantic_settings import NoDecode

from agent_core.llm.cost import ModelPrice
from agent_core.settings import AgentSettings

KNOWN_PROVIDERS = ("groq", "gemini", "openrouter")


class ProviderConfig(BaseModel):
    """Connection details for one OpenAI-compatible provider."""

    model_config = ConfigDict(frozen=True)

    name: str
    base_url: HttpUrl
    api_key: SecretStr
    model: str
    max_concurrency: int = Field(default=4, ge=1)

    @property
    def label(self) -> str:
        """``provider:model``: one entry of the pool, as logs and errors name it."""
        return f"{self.name}:{self.model}"

    @property
    def chat_completions_url(self) -> str:
        """Full URL of the chat completions endpoint."""
        return f"{str(self.base_url).rstrip('/')}/chat/completions"


class LLMSettings(AgentSettings):
    """Agent settings plus the LLM gateway's providers and retry policy.

    Providers are tried in the order of ``LLM_PROVIDERS`` (comma-separated). Each one
    reads ``<NAME>_API_KEY``, ``<NAME>_MODEL``, ``<NAME>_BASE_URL`` and
    ``<NAME>_MAX_CONCURRENCY``; model names come from configuration, never from code.
    """

    llm_providers: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["groq", "gemini"])
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_max_attempts: int = Field(default=3, ge=1, le=10)
    llm_backoff_base_seconds: float = Field(default=0.5, ge=0)
    llm_backoff_max_seconds: float = Field(default=8.0, ge=0)
    llm_rate_limit_max_wait_seconds: float = Field(default=30.0, ge=0)
    """When every entry is rate limited: wait up to this long in total for the earliest reset."""
    llm_rate_limit_default_cooldown_seconds: float = Field(default=10.0, gt=0)
    """How long to skip a model after a 429 that does not say when to retry."""

    llm_cache: Literal["auto", "on", "off"] = "auto"
    """Response cache: ``auto`` turns it on only when ``ENVIRONMENT=development``."""
    llm_cache_dir: Path = Path(".cache/llm")
    llm_prices: dict[str, ModelPrice] = Field(default_factory=dict)
    """US dollars per million tokens by model name, as JSON; models not listed cost 0."""
    llm_trace_content: bool = True
    """Send messages and replies to Langfuse with each generation (usage and cost always)."""

    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"
    groq_base_url: HttpUrl = HttpUrl("https://api.groq.com/openai/v1")
    groq_max_concurrency: int = Field(default=4, ge=1)

    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-flash-latest"
    gemini_base_url: HttpUrl = HttpUrl("https://generativelanguage.googleapis.com/v1beta/openai")
    gemini_max_concurrency: int = Field(default=4, ge=1)

    openrouter_api_key: SecretStr | None = None
    openrouter_model: str = "meta-llama/llama-3.3-70b-instruct:free"
    openrouter_base_url: HttpUrl = HttpUrl("https://openrouter.ai/api/v1")
    openrouter_max_concurrency: int = Field(default=2, ge=1)

    @field_validator("llm_providers", mode="before")
    @classmethod
    def _split_providers(cls, value: object) -> object:
        if isinstance(value, str):
            value = [part for part in value.split(",") if part.strip()]
        if isinstance(value, list):
            entries = [_normalise_entry(str(part)) for part in value]
            names = {entry.split(":", 1)[0] for entry in entries}
            unknown = sorted(names - set(KNOWN_PROVIDERS))
            if unknown:
                msg = f"unknown provider(s) {', '.join(unknown)}; choose from {', '.join(KNOWN_PROVIDERS)}"
                raise ValueError(msg)
            if len(set(entries)) != len(entries):
                msg = "each provider (or provider:model) may appear only once"
                raise ValueError(msg)
            return entries
        return value

    @property
    def cache_enabled(self) -> bool:
        """Whether the response cache is used, after resolving ``auto``."""
        if self.llm_cache == "auto":
            return self.environment == "development"
        return self.llm_cache == "on"

    def provider_configs(self) -> list[ProviderConfig]:
        """Pool entries in fallback order, skipping any whose provider has no API key.

        A bare provider and the same provider with its default model are one entry.
        """
        configs: list[ProviderConfig] = []
        for entry in self.llm_providers:
            name, _, model = entry.partition(":")
            api_key: SecretStr | None = getattr(self, f"{name}_api_key")
            if api_key is None or not api_key.get_secret_value():
                continue
            config = ProviderConfig(
                name=name,
                base_url=getattr(self, f"{name}_base_url"),
                api_key=api_key,
                model=model or getattr(self, f"{name}_model"),
                max_concurrency=getattr(self, f"{name}_max_concurrency"),
            )
            if config.label not in {c.label for c in configs}:
                configs.append(config)
        return configs


def _normalise_entry(entry: str) -> str:
    """``Groq : openai/gpt-oss-20b `` -> ``groq:openai/gpt-oss-20b`` (model names keep their case)."""
    name, sep, model = entry.strip().partition(":")
    if sep and not model.strip():
        msg = f"{entry.strip()!r} names no model after the colon"
        raise ValueError(msg)
    return f"{name.strip().lower()}:{model.strip()}" if sep else name.strip().lower()
