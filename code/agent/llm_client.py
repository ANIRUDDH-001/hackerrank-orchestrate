from __future__ import annotations

import logging
import os
from importlib.util import find_spec
from typing import Any, Literal

logger = logging.getLogger(__name__)

ProviderMode = Literal["groq", "offline"]


def resolve_provider_mode() -> ProviderMode:
    """Resolve the requested provider mode.

    Modes:
    - groq: use Groq API (default)
    - offline: disable live LLM usage
    """
    provider = os.environ.get("SENTINEL_LLM_PROVIDER", "groq").lower().strip()
    if provider not in {"groq", "offline"}:
        raise ValueError(
            "Unknown SENTINEL_LLM_PROVIDER: "
            f"'{provider}'. Valid values: 'groq', 'offline'"
        )
    return provider  # type: ignore[return-value]


def is_live_llm_available(provider: ProviderMode | None = None) -> bool:
    """Return whether the requested mode has live credentials available."""
    provider = provider or resolve_provider_mode()
    if provider == "offline":
        return False
    if provider == "groq":
        return bool(os.environ.get("GROQ_API_KEY")) and find_spec("groq") is not None
    return False


def should_use_live_llm() -> bool:
    """Return True when the configured mode should make live model calls."""
    provider = resolve_provider_mode()
    if provider == "offline":
        return False
    if provider == "groq":
        return is_live_llm_available(provider)
    return False


def get_llm_client() -> Any:
    """Return a configured Groq client."""
    provider = resolve_provider_mode()

    if provider == "offline":
        raise ValueError("Live LLM client requested while SENTINEL_LLM_PROVIDER=offline.")

    if provider == "groq":
        from agent.llm_service import get_groq_client
        return get_groq_client()

    raise ValueError(
        "No live LLM credentials available. "
        "Set GROQ_API_KEY environment variable or use SENTINEL_LLM_PROVIDER=offline."
    )


def get_model_name() -> str:
    """Return the model name based on SENTINEL_MODEL or provider-specific defaults."""
    provider = resolve_provider_mode()
    env_model = os.environ.get("SENTINEL_MODEL", "").strip()

    if env_model:
        return env_model

    if provider == "groq":
        return "openai/gpt-oss-120b"
    return "offline-deterministic"
