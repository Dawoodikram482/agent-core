"""Agent core: the shared foundation for every agent in the Agent Avenger Project."""

from importlib.metadata import PackageNotFoundError, version

from agent_core.bootstrap import bootstrap
from agent_core.llm import ChatResult, LLMGateway, LLMSettings
from agent_core.observability import (
    Tracing,
    TracingUnavailableError,
    bind_correlation_id,
    configure_logging,
    configure_tracing,
    correlation_scope,
    get_correlation_id,
    get_logger,
)
from agent_core.settings import AgentSettings, SettingsError, load_settings

DISTRIBUTION = "agent-avenger-core"
"""The name on PyPI (``pip install agent-avenger-core``); the import name is ``agent_core``."""

try:
    __version__ = version(DISTRIBUTION)
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled checkout
    __version__ = "0.0.0"

__all__ = [
    "AgentSettings",
    "ChatResult",
    "LLMGateway",
    "LLMSettings",
    "SettingsError",
    "Tracing",
    "TracingUnavailableError",
    "__version__",
    "bind_correlation_id",
    "bootstrap",
    "configure_logging",
    "configure_tracing",
    "correlation_scope",
    "get_correlation_id",
    "get_logger",
    "load_settings",
]
