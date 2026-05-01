"""
agent/llm_service.py - Unified LLM Service Layer for Groq

Provides a centralized abstraction for all LLM calls in the agent.
All calls should use execute_llm_call() instead of calling Groq directly.

Supports:
- Groq API (llama-3.3-70b-versatile default)
- Offline deterministic fallback

Key responsibilities:
- Unified LLM call interface
- Response parsing and JSON extraction
- Error handling and logging
- Client instance caching
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)


@dataclass
class LLMCallConfig:
    """Configuration for a single LLM call."""

    system_prompt: str
    user_message: str
    model: str | None = None
    max_tokens: int = 1024
    temperature: float = 0.0


@dataclass
class LLMResponse:
    """Normalized response from any LLM provider."""

    text: str
    raw_response: Any
    model: str
    provider: str
    stop_reason: str | None = None


# ──────────────────────────────────────────────────────────────────────────────
# CLIENT CACHING
# ──────────────────────────────────────────────────────────────────────────────

_client_cache: dict[str, Any] = {}


def _get_groq_client():
    """Get or create cached Groq client."""
    if "groq" in _client_cache:
        return _client_cache["groq"]

    try:
        from groq import Groq
    except ImportError as exc:
        raise ImportError(
            "groq package not installed. Run: pip install -r code/requirements.txt"
        ) from exc

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY environment variable not set. "
            "Set SENTINEL_LLM_PROVIDER=offline to use deterministic fallback."
        )

    logger.debug("Creating new Groq client instance with max_retries=0")
    client = Groq(api_key=api_key, max_retries=0)
    _client_cache["groq"] = client
    return client


# ──────────────────────────────────────────────────────────────────────────────
# PROVIDER ROUTING
# ──────────────────────────────────────────────────────────────────────────────


def _resolve_provider_mode() -> str:
    """Resolve the configured LLM provider mode (Groq or offline)."""
    provider = os.environ.get("SENTINEL_LLM_PROVIDER", "groq").lower().strip()
    if provider not in {"groq", "offline"}:
        raise ValueError(
            f"Unknown SENTINEL_LLM_PROVIDER: '{provider}'. "
            "Valid values: 'groq', 'offline'"
        )
    return provider


def _should_use_live_llm() -> bool:
    """Return True if live LLM mode is enabled and Groq credentials available."""
    provider = _resolve_provider_mode()
    if provider == "offline":
        return False
    if provider == "groq":
        return bool(os.environ.get("GROQ_API_KEY"))
    return False


# ──────────────────────────────────────────────────────────────────────────────
# JSON RESPONSE EXTRACTION
# ──────────────────────────────────────────────────────────────────────────────


def _extract_json_response(raw_text: str) -> dict[str, Any]:
    """Extract JSON object from LLM response text.

    Handles:
    - Plain JSON: { ... }
    - Markdown-wrapped: ```json\n{ ... }\n```
    - JSON in preamble + markdown: "Here's the JSON:\n```json\n{ ... }\n```"

    Args:
        raw_text: The raw text response from the LLM.

    Returns:
        Parsed JSON as dict.

    Raises:
        ValueError: If no valid JSON found or JSON parsing fails.
    """
    # Try to extract JSON from markdown code block first
    json_pattern = r"```(?:json)?\s*\n(.*?)\n```"
    matches = re.findall(json_pattern, raw_text, re.DOTALL)
    if matches:
        json_str = matches[0].strip()
    else:
        # Try to find JSON object directly (assumes it's the main content)
        json_str = raw_text.strip()

    # Parse JSON
    try:
        return json.loads(json_str)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Failed to parse JSON from LLM response: {exc}\n"
            f"Raw text (first 200 chars): {raw_text[:200]}"
        ) from exc


# ──────────────────────────────────────────────────────────────────────────────
# PROVIDER-SPECIFIC IMPLEMENTATIONS
# ──────────────────────────────────────────────────────────────────────────────


FALLBACK_MODELS = [
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "qwen/qwen3-32b",
]


def _call_groq(config: LLMCallConfig) -> LLMResponse:
    """Execute LLM call against Groq API with automatic fallback."""
    client = _get_groq_client()
    
    models_to_try = []
    if config.model and config.model not in FALLBACK_MODELS:
        models_to_try.append(config.model)
    
    for m in FALLBACK_MODELS:
        if m not in models_to_try:
            models_to_try.append(m)

    last_exc = None
    
    for model in models_to_try:
        try:
            logger.debug(
                "Calling Groq: model=%s, max_tokens=%d, temperature=%.1f",
                model,
                config.max_tokens,
                config.temperature,
            )

            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": config.system_prompt},
                    {"role": "user", "content": config.user_message},
                ],
                max_tokens=config.max_tokens,
                temperature=config.temperature,
            )

            # Extract text from Groq response
            text = response.choices[0].message.content
            stop_reason = response.choices[0].finish_reason

            return LLMResponse(
                text=text,
                raw_response=response,
                model=response.model,
                provider="groq",
                stop_reason=stop_reason,
            )
        except Exception as exc:
            # We must catch API errors (RateLimitError, APIError, etc.)
            logger.warning("Groq API call failed with model %s: %s", model, exc)
            last_exc = exc

    # If we exhaust all models, raise the last exception
    # so the caller can fall back to offline mode.
    if last_exc:
        raise last_exc
    raise RuntimeError("No models available to try")


# ──────────────────────────────────────────────────────────────────────────────
# PUBLIC MAIN ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────


def execute_llm_call(
    config: LLMCallConfig,
    fallback_fn: Callable[..., Any] | None = None,
) -> LLMResponse:
    """Execute an LLM call against Groq API.

    Args:
        config: LLMCallConfig with system prompt, user message, model, etc.
        fallback_fn: Optional callback (ignored; kept for interface compatibility).

    Returns:
        LLMResponse with normalized text and metadata.

    Raises:
        ValueError: If GROQ_API_KEY not set or offline mode configured.
        RuntimeError: If Groq API call fails.
    """
    provider = _resolve_provider_mode()

    if not _should_use_live_llm():
        raise ValueError(
            "Live LLM call requested in offline mode. "
            "Set SENTINEL_LLM_PROVIDER=groq and provide GROQ_API_KEY."
        )

    if provider != "groq":
        raise ValueError(f"Invalid provider mode: {provider}. Only 'groq' is supported.")

    try:
        return _call_groq(config)
    except Exception as exc:
        logger.error("Groq API call failed: %s", exc, exc_info=True)
        raise


__all__ = [
    "LLMCallConfig",
    "LLMResponse",
    "execute_llm_call",
    "extract_json_response",
]
