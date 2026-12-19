import json
import re
from typing import Any, Dict, Optional


def _load_openai_key(config_path: str = "config.json") -> Optional[str]:
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        return config.get("openai_key")
    except Exception:
        return None


try:
    from llama_index.llms.openai import OpenAI  # LlamaIndex >= 0.10

    OPENAI_API_KEY = _load_openai_key()
    LLM_AVAILABLE = OPENAI_API_KEY is not None
except Exception:
    OpenAI = None
    OPENAI_API_KEY = None
    LLM_AVAILABLE = False


PROMPT_TEMPLATE = (
    "You are a tool selector. Given a user request, choose one of the tools: "
    "head_to_head, team_record, season_table, league_h2h_all, upcoming_fixtures, live_matches.\n"
    "Use upcoming_fixtures for future or next matches (args: team, opponent, league_name, limit) "
    "and live_matches for games in progress (args: team, league_name). "
    "The other tools cover past results.\n"
    'Respond ONLY with a JSON object with two keys: "tool" and "args".\n'
    '- "tool": one of "head_to_head", "team_record", "season_table", "league_h2h_all", '
    '"upcoming_fixtures", "live_matches".\n'
    '- "args": an object with named arguments. Use ISO dates for any dates.\n'
    "User request:\n"
)


PLAN_PROMPT_TEMPLATE = (
    "You are a query planner. Convert the user request into a list of function calls.\n"
    "Return ONLY JSON with keys: \"plan\" and \"notes\".\n"
    "- \"plan\": list of steps; each step has \"call\" and \"args\".\n"
    "- \"call\": one of \"head_to_head_scores\", \"team_record\", \"season_matches\", "
    "\"build_season_table\", \"build_league_h2h\", \"upcoming_fixtures\", \"live_matches\".\n"
    "- \"args\": object of named arguments using ONLY these signatures:\n"
    "  * head_to_head_scores(team1: str, team2: str, start_date: str | None, end_date: str | None)\n"
    "  * team_record(team: str)\n"
    "  * season_matches(start_date: str | None, end_date: str | None, league_name: str | None)\n"
    "  * build_season_table(rows: list)\n"
    "  * build_league_h2h(rows: list, focus_team: str | None)\n"
    "  * upcoming_fixtures(team: str | None, opponent: str | None, league_name: str | None, limit: int)\n"
    "  * live_matches(team: str | None, league_name: str | None)\n"
    "Use upcoming_fixtures for future/next matches and live_matches for games in progress.\n"
    "- Use ISO dates (YYYY-MM-DD) in start_date/end_date. Do NOT use start_year/end_year.\n"
    "For 'team vs all teams', prefer: season_matches(...) then build_league_h2h(rows, focus_team=TEAM).\n"
    "For 'all pairs', prefer: season_matches(...) then build_league_h2h(rows).\n"
    "If multiple steps are needed, later steps may reference previous outputs by index "
    "using \"$step_N\" in args values.\n"
    "User request:\n"
)


def llm_select_tool(user_query: str, model: str = "gpt-5-nano") -> Optional[Dict[str, Any]]:
    if not LLM_AVAILABLE:
        return None
    try:
        llm = OpenAI(model=model, api_key=OPENAI_API_KEY)
        resp = llm.complete(PROMPT_TEMPLATE + user_query)
        text = (resp.text if hasattr(resp, "text") else str(resp)).strip()
        m = re.search(r"\{.*\}", text, flags=re.S)
        text_json = m.group(0) if m else text
        return json.loads(text_json)
    except Exception:
        return None


def llm_plan_query(user_query: str, model: str = "gpt-5-nano") -> Optional[Dict[str, Any]]:
    if not LLM_AVAILABLE:
        return None
    try:
        llm = OpenAI(model=model, api_key=OPENAI_API_KEY)
        resp = llm.complete(PLAN_PROMPT_TEMPLATE + user_query)
        text = (resp.text if hasattr(resp, "text") else str(resp)).strip()
        m = re.search(r"\{.*\}", text, flags=re.S)
        text_json = m.group(0) if m else text
        return json.loads(text_json)
    except Exception:
        return None


def generate_text_answer(user_query: str, query_result: Dict[str, Any], model: str = "gpt-4o-mini") -> str:
    if not LLM_AVAILABLE:
        return "LLM not available to generate text answer."
    try:
        llm = OpenAI(model=model, api_key=OPENAI_API_KEY)
        prompt = (
            f"User query: {user_query}\n"
            f"Query result: {json.dumps(query_result)}\n"
            "Provide a concise summary answer based on the query result."
        )
        resp = llm.complete(prompt)
        return resp.text if hasattr(resp, "text") else str(resp)
    except Exception as e:
        return f"Failed to generate text answer: {e}"


def generate_text_answer_from_analysis(
    user_query: str,
    analysis: Dict[str, Any],
    model: str = "gpt-4o-mini",
) -> str:
    if not LLM_AVAILABLE:
        return "LLM not available to generate text answer."
    try:
        llm = OpenAI(model=model, api_key=OPENAI_API_KEY)
        prompt = (
            f"User query: {user_query}\n"
            f"Analysis: {json.dumps(analysis)}\n"
            "Provide a concise summary answer based on the analysis."
        )
        resp = llm.complete(prompt)
        return resp.text if hasattr(resp, "text") else str(resp)
    except Exception as e:
        return f"Failed to generate text answer: {e}"
