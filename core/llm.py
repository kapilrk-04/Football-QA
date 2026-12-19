"""OpenAI client setup. The agent loop itself lives in core/agent.py."""
import json
import logging
import os
from typing import Any, Optional

log = logging.getLogger(__name__)

# Any OpenAI chat model that supports tool calling works here.
DEFAULT_MODEL = os.getenv("FOOTQA_MODEL", "gpt-5-mini")


def load_openai_key(config_path: str = "config.json") -> Optional[str]:
    """OPENAI_API_KEY from the environment, else from config.json (either
    "OPENAI_API_KEY" or the older "openai_key")."""
    key = os.getenv("OPENAI_API_KEY")
    if key:
        return key
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        return config.get("OPENAI_API_KEY") or config.get("openai_key")
    except (OSError, ValueError):
        return None


def make_client() -> Optional[Any]:
    """An OpenAI client, or None when there is no key or no SDK (the agent
    then falls back to keyword routing)."""
    key = load_openai_key()
    if not key:
        return None
    try:
        from openai import OpenAI
    except ImportError:
        log.warning("openai package not installed; running without an LLM")
        return None
    return OpenAI(api_key=key)
