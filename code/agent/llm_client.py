from __future__ import annotations

import logging
import os
from typing import Union

import anthropic

logger = logging.getLogger(__name__)

LLMProvider = Union[anthropic.Anthropic, "anthropic.AnthropicBedrock"]


def get_llm_client() -> LLMProvider:
    """
    Return the configured Anthropic client based on SENTINEL_LLM_PROVIDER.

    Supported providers:
    - anthropic (default): direct Anthropic API
    - bedrock: AWS Bedrock via anthropic[bedrock]
    """
    provider = os.environ.get("SENTINEL_LLM_PROVIDER", "anthropic").lower().strip()

    if provider == "bedrock":
        return _get_bedrock_client()
    if provider == "anthropic":
        return _get_anthropic_client()

    raise ValueError(
        f"Unknown SENTINEL_LLM_PROVIDER: '{provider}'. Valid values: 'anthropic', 'bedrock'"
    )


def _get_anthropic_client() -> anthropic.Anthropic:
    """Build a direct Anthropic API client."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY environment variable not set. "
            "Set SENTINEL_LLM_PROVIDER=bedrock to use AWS Bedrock instead."
        )

    logger.info("Using Anthropic direct API")
    return anthropic.Anthropic(api_key=api_key)


def _get_bedrock_client() -> anthropic.AnthropicBedrock:
    """Build an AWS Bedrock client for Claude models."""
    try:
        from anthropic import AnthropicBedrock
    except ImportError as exc:
        raise ImportError(
            "anthropic[bedrock] extra not installed. Run: pip install -r code/requirements.txt"
        ) from exc

    region = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
    aws_key = os.environ.get("AWS_ACCESS_KEY_ID")
    aws_secret = os.environ.get("AWS_SECRET_ACCESS_KEY")

    if not aws_key or not aws_secret:
        raise ValueError("AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY must be set for Bedrock.")

    logger.info("Using AWS Bedrock (region: %s)", region)
    return AnthropicBedrock(
        aws_access_key=aws_key,
        aws_secret_key=aws_secret,
        aws_region=region,
    )


def get_model_name() -> str:
    """
    Return the model name based on SENTINEL_MODEL or provider-specific defaults.
    """
    provider = os.environ.get("SENTINEL_LLM_PROVIDER", "anthropic").lower().strip()
    env_model = os.environ.get("SENTINEL_MODEL", "").strip()

    if env_model:
        return env_model

    if provider == "bedrock":
        return "anthropic.claude-3-5-haiku-20241022-v1:0"

    return "claude-haiku-4-5-20251001"
