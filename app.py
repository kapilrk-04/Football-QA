import json
import os

import gradio as gr

from core import (
    DATA_DIR,
    DB_PATH,
    build_llm_analysis_payload,
    generate_text_answer_from_analysis,
    ingest_league_csvs,
    run_agent_query,
)
from core.db import table_exists


def _ensure_db() -> None:
    if not table_exists(DB_PATH):
        ingest_league_csvs(DATA_DIR, db_path=DB_PATH)


def answer_query(query: str, use_planner: bool, return_plan: bool) -> tuple[str, str]:
    _ensure_db()
    result = run_agent_query(query, use_planner=use_planner, return_plan=return_plan)
    analysis = build_llm_analysis_payload(result)
    answer = generate_text_answer_from_analysis(query, analysis)
    return json.dumps(result, indent=2), answer


with gr.Blocks(title="FootyApp") as demo:
    gr.Markdown("# FootyApp")
    gr.Markdown("Ask questions about football matches and get agentic answers.")

    with gr.Row():
        query_box = gr.Textbox(label="Query", placeholder="e.g., Head-to-head between Chelsea and Arsenal from 2015 to 2022")
    with gr.Row():
        use_planner = gr.Checkbox(label="Use LLM planner", value=True)
        return_plan = gr.Checkbox(label="Return plan details", value=False)

    run_btn = gr.Button("Run")
    result_box = gr.Code(label="Raw Result (JSON)", language="json")
    answer_box = gr.Textbox(label="Answer")

    run_btn.click(
        answer_query,
        inputs=[query_box, use_planner, return_plan],
        outputs=[result_box, answer_box],
    )


if __name__ == "__main__":
    demo.launch()
