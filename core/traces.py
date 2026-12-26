"""Record what the agent does, as raw material for fine-tuning a small model.

Every answered question becomes one JSON line: the full conversation the model
saw (system prompt, history, tool calls, tool results, answer), plus model,
token usage and latency. Thumbs up/down from the UI goes to a separate
feedback file keyed by the trace id. scripts/build_sft_dataset.py later joins
the two, keeps the good conversations and writes a training set.

Off unless FOOTQA_TRACE_DIR is set: the traces contain users' questions, so
turn it on only where you are allowed to keep them.

Layout:
    $FOOTQA_TRACE_DIR/traces-YYYY-MM-DD.jsonl
    $FOOTQA_TRACE_DIR/feedback.jsonl
"""
import glob
import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, Optional

log = logging.getLogger(__name__)

TRACE_DIR_ENV = "FOOTQA_TRACE_DIR"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class TraceLogger:
    def __init__(self, directory: str):
        self.directory = directory
        os.makedirs(directory, exist_ok=True)
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> Optional["TraceLogger"]:
        directory = os.getenv(TRACE_DIR_ENV, "").strip()
        return cls(directory) if directory else None

    def _append(self, name: str, record: Dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock, open(os.path.join(self.directory, name), "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def log(self, question: str, result: Any, *, latency_s: Optional[float] = None, source: str = "app", backend: Optional[str] = None, extra: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """Write one trace and return its id. Only LLM answers are logged:
        keyword-mode answers have no conversation to learn from."""
        if getattr(result, "mode", None) != "llm" or not getattr(result, "messages", None):
            return None
        trace_id = uuid.uuid4().hex
        record = {
            "id": trace_id,
            "ts": _now(),
            "source": source,
            "model": result.model,
            "backend": backend,
            "question": question,
            "messages": result.messages,
            "tool_calls": [
                {"name": c.name, "arguments": c.arguments, "error": c.result.get("error") if isinstance(c.result, dict) else None}
                for c in result.tool_calls
            ],
            "answer": result.answer,
            "usage": result.usage,
            "latency_s": round(latency_s, 3) if latency_s is not None else None,
            **(extra or {}),
        }
        try:
            self._append(f"traces-{record['ts'][:10]}.jsonl", record)
        except OSError:
            log.exception("could not write trace")
            return None
        return trace_id

    def feedback(self, trace_id: str, rating: int, comment: Optional[str] = None) -> None:
        """rating: +1 (liked) or -1 (disliked). The latest rating for a
        trace wins, so un-liking is recorded as rating 0."""
        try:
            self._append("feedback.jsonl", {"trace_id": trace_id, "rating": rating, "comment": comment, "ts": _now()})
        except OSError:
            log.exception("could not write feedback")


def iter_traces(directory: str) -> Iterator[Dict[str, Any]]:
    for path in sorted(glob.glob(os.path.join(directory, "traces-*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except ValueError:
                    log.warning("skipping bad line %s:%d", path, n)


def load_feedback(directory: str) -> Dict[str, int]:
    """trace id -> latest rating."""
    ratings: Dict[str, int] = {}
    path = os.path.join(directory, "feedback.jsonl")
    if not os.path.exists(path):
        return ratings
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            ratings[rec["trace_id"]] = int(rec.get("rating", 0))
    return ratings
