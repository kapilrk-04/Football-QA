"""LLM client setup. The agent loop itself lives in core/agent.py.

Default: OpenRouter with mistralai/mistral-5-nano. It matched gpt-5-mini on
this app's evals at about a ninth of the cost; see "Choosing a model" in
README.md. Which server is used:

    FOOTQA_LLM_BASE_URL set     that server (any OpenAI-compatible API)
    OPENROUTER_API_KEY set      OpenRouter (the default)
    only an OpenAI key          OpenAI with gpt-5-mini, as before the switch
    no key at all               keyword mode (no LLM)

Servers for FOOTQA_LLM_BASE_URL:

    OpenRouter             https://openrouter.ai/api/v1  (key: OPENROUTER_API_KEY)
    OpenAI                 https://api.openai.com/v1     (key: FOOTQA_LLM_API_KEY)
    vLLM                   http://localhost:8000/v1
    Ollama                 http://localhost:11434/v1
    llama.cpp server       http://localhost:8080/v1
    LM Studio              http://localhost:1234/v1
    other hosted APIs      the provider's OpenAI-compatible URL

FOOTQA_MODEL overrides the model, named as that server knows it (on
OpenRouter "vendor/model"; a bare OpenAI name such as "gpt-5-mini" is read as
"openai/gpt-5-mini").

FOOTQA_LLM_EXTRA_BODY is JSON merged into every request, for options a server
adds to the OpenAI protocol. On OpenRouter it defaults to OPENROUTER_OPTIONS
below: fallback models tried in order when the main one fails, only providers
that support every parameter sent (tools included), and none that keep or
train on prompts. Set it to {} to send nothing extra.
"""
import copy
import json
import logging
import os
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

OPENROUTER_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "mistralai/mistral-5-nano"
OPENROUTER_OPTIONS: Dict[str, Any] = {
    "models": ["qwen/qwen3.7-flash", "deepseek/deepseek-v4.1-flash-1214"],
    "provider": {"require_parameters": True, "data_collection": "deny"},
}
OPENAI_MODEL = "gpt-5-mini"


def is_openrouter(base_url: Optional[str]) -> bool:
    return bool(base_url) and "openrouter.ai" in str(base_url)


def _config_openai_key(config_path: str = "config.json") -> Optional[str]:
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        return config.get("OPENAI_API_KEY") or config.get("openai_key")
    except (OSError, ValueError):
        return None


def _resolve_base_url() -> Optional[str]:
    """None means OpenAI itself."""
    explicit = os.getenv("FOOTQA_LLM_BASE_URL", "").strip()
    if explicit:
        return explicit
    if os.getenv("OPENROUTER_API_KEY"):
        return OPENROUTER_URL
    if os.getenv("OPENAI_API_KEY") or _config_openai_key():
        log.info("Using OpenAI (%s). Set OPENROUTER_API_KEY to switch to the cheaper default.", OPENAI_MODEL)
        return None
    return OPENROUTER_URL  # nothing configured: keyword mode until a key is set


def normalize_model(model: str, base_url: Optional[str]) -> str:
    """On OpenRouter, read a bare OpenAI model name as openai/<name>."""
    if is_openrouter(base_url) and "/" not in model and model.startswith(("gpt-", "o1", "o3", "o4")):
        return f"openai/{model}"
    return model


def _default_model(base_url: Optional[str]) -> str:
    chosen = os.getenv("FOOTQA_MODEL", "").strip()
    if chosen:
        return normalize_model(chosen, base_url)
    if is_openrouter(base_url):
        return OPENROUTER_MODEL
    return OPENAI_MODEL if base_url is None else "local"


BASE_URL = _resolve_base_url()
DEFAULT_MODEL = _default_model(BASE_URL)


def _env_extra_body() -> Optional[Dict[str, Any]]:
    raw = os.getenv("FOOTQA_LLM_EXTRA_BODY", "").strip()
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        log.error("FOOTQA_LLM_EXTRA_BODY is not valid JSON; ignoring it")
        return None
    return value if isinstance(value, dict) else None


EXTRA_BODY = _env_extra_body()


def request_options(base_url: Optional[str] = None, fallbacks: bool = True) -> Dict[str, Any]:
    """Keyword arguments to add to chat.completions.create().

    fallbacks=False drops OpenRouter's fallback model list, so a model that
    fails is reported as failing (evals) rather than silently replaced."""
    if EXTRA_BODY is not None:
        body = copy.deepcopy(EXTRA_BODY)
    elif is_openrouter(base_url or BASE_URL):
        body = copy.deepcopy(OPENROUTER_OPTIONS)
    else:
        body = {}
    if not fallbacks:
        body.pop("models", None)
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
    return os.getenv("OPENAI_API_KEY") or _config_openai_key(config_path)


# Kept for callers of the old name.
load_openai_key = load_api_key


def make_client(base_url: Optional[str] = None, api_key: Optional[str] = None) -> Optional[Any]:
    """A chat-completions client, or None when nothing is configured (the
    agent then falls back to keyword routing)."""
    base_url = base_url or BASE_URL
    key = api_key or load_api_key(base_url=base_url)
    if not key and is_openrouter(base_url):
        log.warning("No LLM key: set OPENROUTER_API_KEY. Running in keyword mode.")
        return None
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
    if is_openrouter(base_url):
        return f"{model} (OpenRouter)"
    return f"{model} via {base_url}" if base_url else f"{model} (OpenAI)"
