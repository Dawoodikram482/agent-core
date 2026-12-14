"""On-disk cache of LLM replies, for development.

A reply is stored under a key made of the provider, the model and the whole request
(messages and parameters), so changing any of them is a cache miss. Entries never expire:
delete the folder (``LLM_CACHE_DIR``) to start over. Writes are atomic.

Meant for development runs, where the same prompts are sent again and again and free-tier
quota matters. It is off by default outside development (``LLM_CACHE=auto``).
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent_core.llm.models import ChatResult


class ResponseCache:
    """Stores :class:`ChatResult` replies as JSON files, one per request."""

    def __init__(self, directory: Path) -> None:
        """Create a cache in ``directory`` (created on first write)."""
        self.directory = directory

    @staticmethod
    def key(provider: str, model: str, request: dict[str, Any]) -> str:
        """Stable key: the same provider, model and request always give the same key."""
        canonical = json.dumps(
            {"provider": provider, "model": model, "request": request},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(canonical.encode()).hexdigest()

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> ChatResult | None:
        """The cached reply, or None when missing or unreadable."""
        try:
            return ChatResult.model_validate_json(self._path(key).read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError):
            return None

    def set(self, key: str, result: ChatResult) -> None:
        """Store a reply."""
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                file.write(result.model_dump_json())
            Path(temporary).replace(path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
