"""Core utilities for FootyApp."""

from .config import DATA_DIR, DB_PATH, TABLE_NAME, DEFAULT_LEAGUE
from .ingest import ingest_league_csvs
from .db import (
    get_unique_teams,
    head_to_head_scores,
    team_form,
    team_record,
    season_matches,
    upcoming_fixtures,
    live_matches,
)
from .analysis import analyze_h2h, build_season_table, build_league_h2h
from .query_analysis import analyze_query, QueryContext
from .agent import run_agent_query, run_custom_query
from .llm import generate_text_answer, generate_text_answer_from_analysis
from .planning import execute_plan, format_plan
from .summary import build_llm_analysis_payload

__all__ = [
    "DATA_DIR",
    "DB_PATH",
    "TABLE_NAME",
    "DEFAULT_LEAGUE",
    "ingest_league_csvs",
    "get_unique_teams",
    "head_to_head_scores",
    "team_form",
    "team_record",
    "season_matches",
    "upcoming_fixtures",
    "live_matches",
    "analyze_h2h",
    "build_season_table",
    "build_league_h2h",
    "analyze_query",
    "QueryContext",
    "run_agent_query",
    "run_custom_query",
    "generate_text_answer",
    "generate_text_answer_from_analysis",
    "build_llm_analysis_payload",
    "execute_plan",
    "format_plan",
]
