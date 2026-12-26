"""LLM client setup. The agent loop itself lives in core/agent.py.

The agent talks the OpenAI chat-completions protocol with tool calling, which
almost every serving stack also speaks. Point it at a different server with
FOOTQA_LLM_BASE_URL:

    OpenAI (default)       leave FOOTQA_LLM_BASE_URL unset
    vLLM                   http://localhost:8000/v1
    Ollama                 http://localhost:11434/v1
    llama.cpp server       http://localhost:8080/v1
    LM Studio              http://localhost:1234/v1
    OpenRouter             https://openrouter.ai/api/v1  (key: OPENROUTER_API_KEY)
    other hosted APIs      the provider's OpenAI-compatible URL (Together,
                           Fireworks, Groq, DeepInfra...)

FOOTQA_MODEL names the model as that server knows it (on OpenRouter e.g.
"deepseek/deepseek-v4.1-flash-1214"). Local servers usually need no key; one
is sent anyway because the SDK requires a value.

FOOTQA_LLM_EXTRA_BODY is JSON merged into every request, for options a
server adds to the OpenAI protocol. On OpenRouter, for example:
    {"models": ["fallback/model-1", "fallback/model-2"],
     "provider": {"require_parameters": true, "data_collection": "deny"}}
tries the fallbacks when the main model fails, routes only to providers that
support every parameter sent (tools included), and avoids providers that
keep or train on prompts.
"""
import json
import logging
import os
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("FOOTQA_MODEL", "gpt-5-mini")
BASE_URL = os.getenv("FOOTQA_LLM_BASE_URL") or None


def _extra_body() -> Dict[str, Any]:
    raw = os.getenv("FOOTQA_LLM_EXTRA_BODY", "").strip()
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except ValueError:
        log.error("FOOTQA_LLM_EXTRA_BODY is not valid JSON; ignoring it")
        return {}
    return value if isinstance(value, dict) else {}


EXTRA_BODY = _extra_body()


def request_options(extra_body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Keyword arguments to add to chat.completions.create()."""
    body = EXTRA_BODY if extra_body is None else extra_body
    return {"extra_body": body} if body else {}


def response_cost(resp: Any) -> Optional[float]:
    """The request's cost in USD when the server reports it (OpenRouter does,
    in usage.cost); None otherwise."""
    usage = getattr(resp, "usage", None)
    if usage is None:
        return None
    cost = getattr(usage, "cost", None)
    if cost is None:
        cost = (getattr(usage, "model_extra", None) or {}).get("cost")
    try:
        return float(cost) if cost is not None else None
    except (TypeError, ValueError):
        return None


def add_usage(totals: Dict[str, Any], resp: Any) -> None:
    """Add one response's token counts (and cost, when known) to totals."""
    totals["model_calls"] = totals.get("model_calls", 0) + 1
    usage = getattr(resp, "usage", None)
    if usage is not None:
        totals["prompt_tokens"] = totals.get("prompt_tokens", 0) + (getattr(usage, "prompt_tokens", 0) or 0)
        totals["completion_tokens"] = totals.get("completion_tokens", 0) + (getattr(usage, "completion_tokens", 0) or 0)
    cost = response_cost(resp)
    if cost is not None:
        totals["cost_usd"] = round(totals.get("cost_usd", 0.0) + cost, 8)


def is_openrouter(base_url: Optional[str]) -> bool:
    return bool(base_url) and "openrouter.ai" in base_url


def load_api_key(config_path: str = "config.json", base_url: Optional[str] = None) -> Optional[str]:
    """The key for the configured server.

    Another server (FOOTQA_LLM_BASE_URL): FOOTQA_LLM_API_KEY, or
    OPENROUTER_API_KEY for OpenRouter. The OpenAI key is never sent to
    anyone but OpenAI.
    OpenAI: OPENAI_API_KEY, then config.json ("OPENAI_API_KEY" or the older
    "openai_key")."""
    base_url = base_url or BASE_URL
    if base_url:
        key = os.getenv("FOOTQA_LLM_API_KEY")
        if not key and is_openrouter(base_url):
            key = os.getenv("OPENROUTER_API_KEY")
        return key or None
    key = os.getenv("OPENAI_API_KEY")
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
    key = api_key or load_api_key(base_url=base_url)
    if not key and base_url:
        if is_openrouter(base_url):
            log.warning("OpenRouter needs a key: set OPENROUTER_API_KEY")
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
    if is_openrouter(base_url):
        return f"{model} (OpenRouter)"
    return f"{model} via {base_url}" if base_url else f"{model} (OpenAI)"
