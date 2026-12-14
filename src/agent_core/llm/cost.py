"""Estimated cost of LLM calls, from prices in configuration.

Prices are per million tokens, in US dollars, keyed by model name. A model with no price
costs 0, which is right for free tiers (Groq, Gemini and OpenRouter ``:free`` models).
Set prices with ``LLM_PRICES`` as JSON, for example::

    LLM_PRICES='{"gemini-2.5-flash": {"input": 0.30, "output": 2.50}}'
"""

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field

from agent_core.llm.models import TokenUsage


class ModelPrice(BaseModel):
    """Price of one model, in US dollars per million tokens."""

    model_config = ConfigDict(frozen=True)

    input: float = Field(default=0.0, ge=0)
    output: float = Field(default=0.0, ge=0)


def estimate_cost(usage: TokenUsage, price: ModelPrice | None) -> float:
    """Dollars for one call; 0 when the model has no price."""
    if price is None:
        return 0.0
    return round(
        usage.prompt_tokens / 1_000_000 * price.input + usage.completion_tokens / 1_000_000 * price.output,
        8,
    )


def price_for(prices: Mapping[str, ModelPrice], *models: str) -> ModelPrice | None:
    """The first price found for any of ``models`` (configured name, then reported name)."""
    return next((prices[model] for model in models if model in prices), None)
