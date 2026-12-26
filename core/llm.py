"""LLM client setup. The agent loop itself lives in core/agent.py.

The agent talks the OpenAI chat-completions protocol with tool calling, which
almost every serving stack also speaks. Point it at a different server with
FOOTQA_LLM_BASE_URL:

    OpenAI (default)       leave FOOTQA_LLM_BASE_URL unset
    vLLM                   http://localhost:8000/v1
    Ollama                 http://localhost:11434/v1
    llama.cpp server       http://localhost:8080/v1
    LM Studio              http://localhost:1234/v1
    hosted open models     the provider's OpenAI-compatible URL (Together,
                           Fireworks, Groq, OpenRouter, DeepInfra...)

FOOTQA_MODEL names the model as that server knows it. Local servers usually
need no key; one is sent anyway because the SDK requires a value.
"""
import json
import logging
import os
from typing import Any, Optional

log = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("FOOTQA_MODEL", "gpt-5-mini")
BASE_URL = os.getenv("FOOTQA_LLM_BASE_URL") or None


def load_api_key(config_path: str = "config.json") -> Optional[str]:
    """FOOTQA_LLM_API_KEY, then OPENAI_API_KEY, then config.json (either
    "OPENAI_API_KEY" or the older "openai_key")."""
    key = os.getenv("FOOTQA_LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if key:
        return key
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        return config.get("OPENAI_API_KEY") or config.get("openai_key")
    except (OSError, ValueError):
        return None


# Kept for callers of the old name.
load_openai_key = load_api_key


def make_client(base_url: Optional[str] = None, api_key: Optional[str] = None) -> Optional[Any]:
    """A chat-completions client, or None when nothing is configured (the
    agent then falls back to keyword routing)."""
    base_url = base_url or BASE_URL
    key = api_key or load_api_key()
    if not key and base_url:
        key = "not-needed"  # self-hosted servers ignore it
    if not key:
        return None
    try:
        from openai import OpenAI
    except ImportError:
        log.warning("openai package not installed; running without an LLM")
        return None
    return OpenAI(api_key=key, base_url=base_url)


def describe_backend(model: str = DEFAULT_MODEL, base_url: Optional[str] = None) -> str:
    base_url = base_url or BASE_URL
    return f"{model} via {base_url}" if base_url else f"{model} (OpenAI)"
