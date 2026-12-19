"""Core library for FootyApp: data access, team-name mapping, skills and the agent."""

from .agent import AgentResult, FootballAgent
from .config import DATA_DIR, DB_PATH, DEFAULT_LEAGUE, TABLE_NAME
from .ingest import ingest_league_csvs
from .skills import SkillContext, SkillRegistry

__all__ = [
    "AgentResult",
    "DATA_DIR",
    "DB_PATH",
    "DEFAULT_LEAGUE",
    "FootballAgent",
    "SkillContext",
    "SkillRegistry",
    "TABLE_NAME",
    "ingest_league_csvs",
]
