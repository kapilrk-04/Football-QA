"""Turn logged agent conversations into a supervised fine-tuning set.

Sources (both are trace files written by core/traces.py):
  * app traces: real user questions; kept unless the user disliked the
    answer (or, with require_like, only when they liked it);
  * distilled traces (scripts/distill.py): a strong model answering
    synthetic questions; kept only when its calls matched the gold ones.

Output records use the Hugging Face chat format that TRL and most training
tools read:
    {"messages": [...], "tools": [...]}
with tool-call arguments as JSON objects (chat templates such as Qwen's call
`tojson` on them; a string would be encoded twice).
"""
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Set

FAILED_ANSWERS = ("I couldn't produce an answer", "The language model is unavailable")


def normalize_question(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _arguments(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value or "{}")
        except ValueError:
            return {}
    return value or {}


def to_chat_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    names_by_id: Dict[str, str] = {}
    for m in messages:
        role = m["role"]
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = tc["function"]
                names_by_id[tc.get("id", "")] = fn["name"]
                calls.append({"type": "function", "function": {"name": fn["name"], "arguments": _arguments(fn.get("arguments"))}})
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        elif role == "tool":
            out.append({"role": "tool", "name": names_by_id.get(m.get("tool_call_id", ""), ""), "content": m.get("content") or ""})
        else:
            out.append({"role": role, "content": m.get("content") or ""})
    return out


def keep_trace(trace: Dict[str, Any], rating: Optional[int], known_skills: Set[str], require_like: bool = False) -> Optional[str]:
    """None to keep the trace, else the reason it is dropped."""
    if trace.get("source") == "distill":
        if not trace.get("verified"):
            return "distilled, calls did not match gold"
    elif require_like and rating != 1:
        return "not liked"
    if rating is not None and rating < 0:
        return "disliked"
    answer = trace.get("answer") or ""
    if not answer.strip() or any(answer.startswith(f) for f in FAILED_ANSWERS):
        return "no answer"
    if any(c["name"] not in known_skills for c in trace.get("tool_calls", [])):
        return "calls a skill that no longer exists"
    msgs = trace.get("messages") or []
    if not msgs or msgs[-1].get("role") != "assistant" or msgs[-1].get("tool_calls"):
        return "conversation does not end in an answer"
    return None


def build_records(
    traces: Iterable[Dict[str, Any]],
    ratings: Dict[str, int],
    tools: List[Dict[str, Any]],
    holdout_questions: Iterable[str] = (),
    require_like: bool = False,
) -> Dict[str, Any]:
    """Returns {"records": [...], "dropped": {reason: count}}. Liked app
    traces are preferred over others when the same question repeats."""
    known = {t["function"]["name"] for t in tools}
    holdout = {normalize_question(q) for q in holdout_questions}
    dropped: Dict[str, int] = {}
    best: Dict[str, Any] = {}

    def drop(reason: str) -> None:
        dropped[reason] = dropped.get(reason, 0) + 1

    for trace in traces:
        rating = ratings.get(trace.get("id", ""))
        reason = keep_trace(trace, rating, known, require_like)
        key = normalize_question(trace.get("question", ""))
        if reason is None and key in holdout:
            reason = "question is in the eval set"
        if reason:
            drop(reason)
            continue
        score = (rating or 0, trace.get("source") == "distill", trace.get("ts", ""))
        if key in best:
            drop("duplicate question")
            if score <= best[key][0]:
                continue
        best[key] = (score, trace)

    records = [{"messages": to_chat_messages(t["messages"]), "tools": tools, "id": t.get("id")} for _, t in best.values()]
    return {"records": records, "dropped": dropped}
