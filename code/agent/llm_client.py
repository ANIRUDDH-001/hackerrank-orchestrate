import os

import anthropic


def get_model_name() -> str:
    return os.environ.get("SENTINEL_MODEL", "claude-sonnet-4-20250514")

def get_llm_client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY environment variable not set")
    return anthropic.Anthropic(api_key=api_key)
