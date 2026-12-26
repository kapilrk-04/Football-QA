"""FootyApp web UI.

    python app.py                      # http://localhost:7860

Environment:
    FOOTQA_DB_PATH      SQLite file (default match_db.sqlite3)
    OPENAI_API_KEY      enables the LLM agent; without it, keyword routing
    FOOTQA_MODEL        model name (default gpt-5-mini)
    FOOTQA_LLM_BASE_URL any OpenAI-compatible server instead of OpenAI
                        (vLLM, Ollama, llama.cpp...; see core/llm.py)
    FOOTQA_TRACE_DIR    log conversations and thumbs up/down here, as
                        fine-tuning data (off when unset; see core/traces.py)
    FOOTQA_AUTH         optional logins, "user:password,user2:password2"
    GRADIO_SERVER_NAME  0.0.0.0 to listen on all interfaces (set in Docker)
"""
import logging
import os
import sqlite3
import time
from collections import OrderedDict

import gradio as gr

from core import DATA_DIR, DB_PATH, FootballAgent, ingest_league_csvs
from core.db import table_exists
from core.llm import describe_backend
from core.traces import TraceLogger

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

EXAMPLES = [
    "Premier League table 2003-2004",
    "When do Arsenal play next?",
    "Liverpool's biggest ever win",
    "Barcelona vs Real Madrid head to head since 2010",
    "Which league had the most goals per game in 2022-2023?",
    "Which Premier League referee gives the most cards?",
]


def _ensure_db() -> None:
    if not table_exists(DB_PATH):
        ingest_league_csvs(DATA_DIR, db_path=DB_PATH)


_ensure_db()
agent = FootballAgent(db_file=DB_PATH)
tracer = TraceLogger.from_env()
# Answer text -> trace id, so a thumbs up/down can find its trace.
_recent_traces: "OrderedDict[str, str]" = OrderedDict()


def data_status() -> str:
    conn = sqlite3.connect(DB_PATH)
    try:
        latest = conn.execute("SELECT MAX(Date) FROM matches").fetchone()[0]
        refreshed = None
        if table_exists(DB_PATH, "fixtures"):
            refreshed = conn.execute("SELECT MAX(updated_at) FROM fixtures").fetchone()[0]
    finally:
        conn.close()
    mode = f"LLM agent ({describe_backend(agent.model)})" if agent.client else "keyword mode (set OPENAI_API_KEY or FOOTQA_LLM_BASE_URL for the full agent)"
    parts = [f"Latest result in the data: **{latest}**"]
    parts.append(f"last refresh: **{refreshed[:16].replace('T', ' ')} UTC**" if refreshed else "no live feed connected yet")
    parts.append(mode)
    return " · ".join(parts)


def respond(message: str, history: list):
    started = time.monotonic()
    result = agent.ask(message, history)
    trace_id = None
    if tracer:
        trace_id = tracer.log(message, result, latency_s=time.monotonic() - started, backend=describe_backend(agent.model))
        if trace_id:
            _recent_traces[result.answer.strip()] = trace_id
            while len(_recent_traces) > 2000:
                _recent_traces.popitem(last=False)
    return result.answer, {"mode": result.mode, "trace_id": trace_id, "skills_called": result.trace()}


def _message_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return _message_text(value.get("content") or value.get("text") or value.get("value") or "")
    if isinstance(value, (list, tuple)):
        return "".join(_message_text(v) for v in value)
    return str(value or "")


def on_like(data: gr.LikeData):
    if not tracer:
        return
    trace_id = _recent_traces.get(_message_text(data.value).strip())
    if not trace_id:
        logging.getLogger("app").info("feedback for an answer with no trace; ignored")
        return
    rating = 1 if data.liked is True else -1 if data.liked is False else 0
    tracer.feedback(trace_id, rating)


with gr.Blocks(title="FootyApp") as demo:
    gr.Markdown("# FootyApp\nAsk about results, tables, head-to-heads, team and referee stats, and upcoming fixtures in the top five European leagues.")
    status = gr.Markdown()
    trace = gr.JSON(label="Trace", render=False)
    chatbot = gr.Chatbot(height=520)
    if tracer:
        chatbot.like(on_like)
    gr.ChatInterface(
        respond,
        chatbot=chatbot,
        examples=EXAMPLES,
        additional_outputs=[trace],
    )
    with gr.Accordion("Skills called for the last answer", open=False):
        trace.render()
    demo.load(data_status, outputs=status)


def _auth():
    raw = os.getenv("FOOTQA_AUTH", "").strip()
    if not raw:
        return None
    return [tuple(pair.split(":", 1)) for pair in raw.split(",") if ":" in pair]


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=8).launch(auth=_auth(), server_port=int(os.getenv("PORT", "7860")))
