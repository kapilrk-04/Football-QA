from datetime import date, datetime, timezone
import sqlite3
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .analysis import analyze_h2h, build_league_h2h, build_season_table
from .config import DEFAULT_LEAGUE
from .db import head_to_head_scores, live_matches, season_matches, team_record, upcoming_fixtures
from .query_analysis import QueryContext


def format_plan(plan: Dict[str, Any]) -> str:
    if not plan or "plan" not in plan:
        return "No plan available."
    lines = ["Planned operations:"]
    for i, step in enumerate(plan.get("plan", []), start=1):
        call = step.get("call", "<unknown>")
        args = step.get("args", {})
        args_str = ", ".join(f"{k}={repr(v)}" for k, v in args.items())
        lines.append(f"{i}. {call}({args_str})")
    if plan.get("notes"):
        lines.append(f"Notes: {plan['notes']}")
    return "\n".join(lines)


def resolve_step_arg(value: Any, prior_outputs: List[Any]) -> Any:
    if isinstance(value, list):
        return [resolve_step_arg(v, prior_outputs) for v in value]
    if isinstance(value, dict):
        return {k: resolve_step_arg(v, prior_outputs) for k, v in value.items()}
    if isinstance(value, str) and value.startswith("$step_"):
        try:
            step_ref = value.split("_", 1)[1]
            if "." in step_ref:
                step_idx_str, field = step_ref.split(".", 1)
                idx = int(step_idx_str) - 1
                base = prior_outputs[idx]
                if isinstance(base, dict) and field in base:
                    return base[field]
                return base
            idx = int(step_ref) - 1
            return prior_outputs[idx]
        except Exception:
            return value
    return value


def plan_wants_table(user_query: str) -> bool:
    q = user_query.lower()
    return any(k in q for k in ["table", "standings", "points", "league table"])


def default_date_range() -> Tuple[str, str]:
    today = date.today()
    try:
        start = today.replace(year=today.year - 10)
    except ValueError:
        start = today - pd.Timedelta(days=365 * 10)
    return start.isoformat(), today.isoformat()


def infer_default_league(db_file: str) -> Optional[str]:
    try:
        conn = sqlite3.connect(db_file)
        cur = conn.cursor()
        cur.execute(
            "SELECT league_name, COUNT(*) AS c FROM matches "
            "WHERE league_name NOT LIKE 'season-%' AND league_name NOT LIKE '%.csv' "
            "GROUP BY league_name ORDER BY c DESC LIMIT 1"
        )
        row = cur.fetchone()
        conn.close()
        return row[0] if row else None
    except Exception:
        return None


def infer_league_from_teams(teams: Sequence[str], db_file: str) -> Optional[str]:
    if not teams:
        return infer_default_league(db_file)
    try:
        conn = sqlite3.connect(db_file)
        cur = conn.cursor()
        placeholders = ",".join(["?"] * len(teams))
        query = f"""
        SELECT league_name, COUNT(*) AS c
        FROM matches
        WHERE (HomeTeam IN ({placeholders}) OR AwayTeam IN ({placeholders}))
          AND league_name NOT LIKE 'season-%' AND league_name NOT LIKE '%.csv'
        GROUP BY league_name
        ORDER BY c DESC
        LIMIT 1
        """
        cur.execute(query, tuple(teams) + tuple(teams))
        row = cur.fetchone()
        conn.close()
        return row[0] if row else infer_default_league(db_file)
    except Exception:
        return infer_default_league(db_file)


def infer_league_from_query(user_query: str) -> Optional[str]:
    q = user_query.lower()
    aliases = {
        "premier league": "premier-league",
        "epl": "premier-league",
        "england": "premier-league",
        "la liga": "la-liga",
        "laliga": "la-liga",
        "spain": "la-liga",
        "serie a": "serie-a",
        "italy": "serie-a",
        "bundesliga": "bundesliga",
        "germany": "bundesliga",
        "ligue 1": "ligue-1",
        "ligue1": "ligue-1",
        "france": "ligue-1",
    }
    for key, val in aliases.items():
        if key in q:
            return val
    return None


def apply_default_league_to_plan(plan: Dict[str, Any], league_name: Optional[str]) -> None:
    if not league_name:
        return
    for step in plan.get("plan", []):
        if step.get("call") == "season_matches":
            args = step.get("args", {}) or {}
            if not args.get("league_name"):
                args["league_name"] = league_name
                step["args"] = args


def normalize_league_h2h_plan(plan: Dict[str, Any], context: QueryContext, league_name: Optional[str]) -> None:
    if not any(step.get("call") == "build_league_h2h" for step in plan.get("plan", [])):
        return
    start_date = context.start_date
    end_date = context.end_date
    if not start_date and not end_date:
        start_date, end_date = default_date_range()
    focus_team = context.teams[0] if len(context.teams) == 1 else None
    plan["plan"] = [
        {"call": "season_matches", "args": {"start_date": start_date, "end_date": end_date, "league_name": league_name}},
        {"call": "build_league_h2h", "args": {"rows": "$step_1", "focus_team": focus_team}},
    ]


def execute_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    if not plan or "plan" not in plan:
        return {"error": "no plan to execute", "plan": plan}

    call_map = {
        "head_to_head_scores": head_to_head_scores,
        "team_record": team_record,
        "season_matches": season_matches,
        "build_season_table": build_season_table,
        "build_league_h2h": build_league_h2h,
        "upcoming_fixtures": upcoming_fixtures,
        "live_matches": live_matches,
    }

    outputs = []
    analyses: List[Optional[Dict[str, Any]]] = []
    for step in plan.get("plan", []):
        call = step.get("call")
        args = step.get("args", {}) or {}
        if call in {"head_to_head_scores", "season_matches"}:
            if "start_date" not in args and "end_date" not in args:
                start_date, end_date = default_date_range()
                args["start_date"] = start_date
                args["end_date"] = end_date
        if call == "season_matches":
            if not args.get("league_name"):
                args["league_name"] = DEFAULT_LEAGUE
        if call == "head_to_head_scores":
            if "team_a" in args and "team1" not in args:
                args["team1"] = args.pop("team_a")
            if "team_b" in args and "team2" not in args:
                args["team2"] = args.pop("team_b")
            if "start_year" in args and "start_date" not in args:
                args["start_date"] = f"{int(args.pop('start_year')):04d}-01-01"
            if "end_year" in args and "end_date" not in args:
                args["end_date"] = f"{int(args.pop('end_year')):04d}-12-31"
        if call == "build_league_h2h":
            if "team" in args and "focus_team" not in args:
                args["focus_team"] = args.pop("team")
        if call not in call_map:
            outputs.append({"error": "unknown call", "call": call, "args": args})
            analyses.append(None)
            continue
        resolved_args = {k: resolve_step_arg(v, outputs) for k, v in args.items()}
        try:
            result = call_map[call](**resolved_args)
            outputs.append(result)
            if call == "head_to_head_scores":
                analyses.append(analyze_h2h(result))
            elif call in ("upcoming_fixtures", "live_matches"):
                # Give the answer writer the current time so "next" is meaningful.
                now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                analyses.append({call: result, "now_utc": now})
            else:
                analyses.append(None)
        except Exception as e:
            outputs.append({"error": str(e), "call": call, "args": resolved_args})
            analyses.append(None)

    return {"plan": plan, "outputs": outputs, "analysis": analyses}
