"""Skill registry: discovers the skills in skills/ and runs them safely.

A skill is a folder under skills/ with two files:

    SKILL.md   YAML front matter (name, description, examples) followed by
               guidance for the model. The description is what the model sees
               when deciding which tool to call; the guidance is sent back with
               the skill's result, so it only costs tokens when the skill is used.
    skill.py   PARAMETERS (a JSON schema for the arguments) and
               run(ctx, **args) returning a JSON-serializable dict.

The registry turns every skill into an OpenAI function-calling tool, checks
and coerces arguments before a skill runs, maps team names onto DB names, and
turns exceptions into error results the model can recover from.
"""
import importlib.util
import json
import logging
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

from .config import DB_PATH, FIXTURES_TABLE, TABLE_NAME
from .teams import TeamResolver

log = logging.getLogger(__name__)

SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"

LEAGUES = ["premier-league", "la-liga", "serie-a", "bundesliga", "ligue-1"]
SEASON_PATTERN = re.compile(r"^(\d{4})\s*[-/]\s*(\d{2}|\d{4})$")
# Results larger than this are truncated before they go back to the model.
MAX_RESULT_CHARS = 16000


class SkillError(Exception):
    """An error the model should see and can fix (bad argument, unknown team)."""


# --- context passed to every skill ----------------------------------------

@dataclass
class SkillContext:
    db_file: str = DB_PATH
    now: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    _teams: Optional[TeamResolver] = None

    @property
    def teams(self) -> TeamResolver:
        if self._teams is None:
            with self.connect() as conn:
                self._teams = TeamResolver.from_db(conn, (TABLE_NAME, FIXTURES_TABLE))
        return self._teams

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_file, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def query(self, sql: str, params: Tuple[Any, ...] = ()) -> List[Dict[str, Any]]:
        conn = self.connect()
        try:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def table_exists(self, table: str) -> bool:
        return bool(self.query("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)))

    def resolve_team(self, name: str, league: Optional[str] = None) -> str:
        found = self.teams.match(league, name)
        if found:
            return found
        hint = self.teams.suggest(name)
        raise SkillError(
            f"unknown team {name!r}" + (f"; did you mean {', '.join(hint)}?" if hint else "")
            + " Use list_teams to see exact names."
        )

    def date_range(
        self,
        season: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        default: str = "all",
    ) -> Tuple[Optional[str], Optional[str], str]:
        """(start, end, label) from a season or explicit dates.

        default: "all" for no limit, "current" for the latest season with data."""
        if season:
            start, end = season_bounds(season)
            return start, end, f"season {season_label(season)}"
        if start_date or end_date:
            return start_date, end_date, f"{start_date or 'start of data'} to {end_date or 'latest'}"
        if default == "current":
            latest = self.latest_season()
            if latest:
                start, end = season_bounds(latest)
                return start, end, f"season {latest} (latest with data)"
        return None, None, "all matches in the database"

    def latest_season(self, league: Optional[str] = None) -> Optional[str]:
        sql = f"SELECT MAX(Date) AS d FROM {TABLE_NAME}" + (" WHERE league_name = ?" if league else "")
        rows = self.query(sql, (league,) if league else ())
        last = rows[0]["d"] if rows else None
        if not last:
            return None
        d = date.fromisoformat(last)
        start = d.year if d.month >= 7 else d.year - 1
        return f"{start}-{start + 1}"


def season_bounds(season: str) -> Tuple[str, str]:
    """'2023-2024' / '2023/24' / '2023' -> ('2023-07-01', '2024-06-30')."""
    s = season.strip()
    m = SEASON_PATTERN.match(s)
    if m:
        start = int(m.group(1))
    elif re.fullmatch(r"\d{4}", s):
        start = int(s)
    else:
        raise SkillError(f"bad season {season!r}; use the form 2023-2024")
    return f"{start}-07-01", f"{start + 1}-06-30"


def season_label(season: str) -> str:
    start = int(season_bounds(season)[0][:4])
    return f"{start}-{start + 1}"


def date_clause(start: Optional[str], end: Optional[str], column: str = "Date") -> Tuple[str, List[str]]:
    sql, params = "", []
    if start:
        sql += f" AND {column} >= ?"
        params.append(start)
    if end:
        sql += f" AND {column} <= ?"
        params.append(end)
    return sql, params


# --- shared parameter definitions for skill.py files ------------------------

def team_param(description: str = "Team name, any common spelling (e.g. 'Man United', 'Manchester United').") -> Dict[str, Any]:
    return {"type": "string", "description": description, "x-team": True}


LEAGUE_PARAM = {"type": "string", "enum": LEAGUES, "description": "League. Omit for all leagues."}
SEASON_PARAM = {
    "type": "string",
    "description": "Season as 'YYYY-YYYY', e.g. '2023-2024' (July to June). Takes priority over dates.",
}
START_DATE_PARAM = {"type": "string", "format": "date", "description": "First date to include, YYYY-MM-DD."}
END_DATE_PARAM = {"type": "string", "format": "date", "description": "Last date to include, YYYY-MM-DD."}
VENUE_PARAM = {
    "type": "string",
    "enum": ["all", "home", "away"],
    "description": "Only the team's home games, away games, or all (default).",
}
PERIOD_PARAMS = {"season": SEASON_PARAM, "start_date": START_DATE_PARAM, "end_date": END_DATE_PARAM}


# --- skills ----------------------------------------------------------------

@dataclass
class Skill:
    name: str
    description: str
    guidance: str
    parameters: Dict[str, Any]
    run: Callable[..., Dict[str, Any]]
    examples: List[str] = field(default_factory=list)
    path: Optional[Path] = None

    def tool_schema(self) -> Dict[str, Any]:
        description = " ".join(self.description.split())
        if self.examples:
            description += " Examples: " + "; ".join(f'"{e}"' for e in self.examples)
        return {
            "type": "function",
            "function": {"name": self.name, "description": description, "parameters": _public_schema(self.parameters)},
        }


def _public_schema(value: Any) -> Any:
    """Drop our own "x-..." annotations before the schema goes to the API."""
    if isinstance(value, dict):
        return {k: _public_schema(v) for k, v in value.items() if not str(k).startswith("x-")}
    if isinstance(value, list):
        return [_public_schema(v) for v in value]
    return value


def _parse_skill_md(path: Path) -> Tuple[Dict[str, Any], str]:
    text = path.read_text(encoding="utf-8")
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, flags=re.S)
    if not m:
        raise ValueError(f"{path}: missing YAML front matter")
    meta = yaml.safe_load(m.group(1)) or {}
    return meta, m.group(2).strip()


def load_skill(folder: Path) -> Skill:
    meta, body = _parse_skill_md(folder / "SKILL.md")
    spec = importlib.util.spec_from_file_location(f"skills.{folder.name}", folder / "skill.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    name = meta.get("name") or folder.name
    if name != folder.name:
        raise ValueError(f"{folder}: name {name!r} must match the folder name")
    if not meta.get("description"):
        raise ValueError(f"{folder}: SKILL.md needs a description")
    params = getattr(module, "PARAMETERS", {"type": "object", "properties": {}})
    params.setdefault("type", "object")
    params.setdefault("properties", {})
    return Skill(
        name=name,
        description=meta["description"],
        guidance=body,
        parameters=params,
        run=module.run,
        examples=list(meta.get("examples") or []),
        path=folder,
    )


class SkillRegistry:
    def __init__(self, skills: Dict[str, Skill]):
        self.skills = skills

    @classmethod
    def load(cls, directory: Path = SKILLS_DIR) -> "SkillRegistry":
        skills = {}
        for folder in sorted(p for p in directory.iterdir() if p.is_dir()):
            if folder.name.startswith(("_", ".")) or not (folder / "SKILL.md").exists():
                continue
            skill = load_skill(folder)
            skills[skill.name] = skill
        return cls(skills)

    def tool_schemas(self) -> List[Dict[str, Any]]:
        return [s.tool_schema() for s in self.skills.values()]

    def call(self, name: str, args: Any, ctx: SkillContext) -> Dict[str, Any]:
        """Run a skill. Never raises: failures come back as {"error": ...}."""
        skill = self.skills.get(name)
        if skill is None:
            return {"error": f"unknown skill {name!r}; available: {sorted(self.skills)}"}
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except ValueError as exc:
                return {"error": f"arguments are not valid JSON: {exc}"}
        if not isinstance(args, dict):
            return {"error": "arguments must be a JSON object"}
        try:
            clean = validate_args(skill.parameters, args, ctx)
            result = skill.run(ctx, **clean)
        except SkillError as exc:
            return {"error": str(exc)}
        except Exception as exc:  # a bug in a skill should not crash the chat
            log.exception("skill %s failed", name)
            return {"error": f"{name} failed: {type(exc).__name__}: {exc}"}
        return result


def validate_args(schema: Dict[str, Any], args: Dict[str, Any], ctx: SkillContext) -> Dict[str, Any]:
    """Check args against a skill's schema, coerce simple types, and map
    parameters marked "x-team": true onto DB team names."""
    props: Dict[str, Any] = schema.get("properties", {})
    clean: Dict[str, Any] = {}
    for key, value in args.items():
        if key not in props:
            raise SkillError(f"unexpected argument {key!r}; allowed: {sorted(props)}")
        if value is None or value == "":
            continue
        spec = props[key]
        typ = spec.get("type")
        try:
            if typ == "integer":
                value = int(value)
            elif typ == "number":
                value = float(value)
            elif typ == "boolean" and isinstance(value, str):
                value = value.strip().lower() in ("true", "1", "yes")
            elif typ == "string":
                value = str(value).strip()
        except (TypeError, ValueError):
            raise SkillError(f"{key} must be {typ}, got {value!r}") from None
        if "enum" in spec and value not in spec["enum"]:
            raise SkillError(f"{key} must be one of {spec['enum']}, got {value!r}")
        if typ in ("integer", "number"):
            if "minimum" in spec and value < spec["minimum"]:
                raise SkillError(f"{key} must be >= {spec['minimum']}")
            if "maximum" in spec and value > spec["maximum"]:
                value = spec["maximum"]
        if spec.get("format") == "date":
            try:
                date.fromisoformat(value)
            except ValueError:
                raise SkillError(f"{key} must be a YYYY-MM-DD date, got {value!r}") from None
        if key == "season":
            value = season_label(value)
        clean[key] = value
    for key in schema.get("required", []):
        if key not in clean:
            raise SkillError(f"missing required argument {key!r}")
    league = clean.get("league")
    for key, spec in props.items():
        if spec.get("x-team") and key in clean:
            clean[key] = ctx.resolve_team(clean[key], league)
    return clean
