import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional

from .analysis import analyze_h2h, build_league_h2h, build_season_table
from .config import DATA_DIR, DB_PATH, DEFAULT_LEAGUE, TABLE_NAME
from .db import (
    get_unique_teams,
    has_fixture_data,
    head_to_head_scores,
    live_matches,
    season_matches,
    team_record,
    table_exists,
    upcoming_fixtures,
)
from .ingest import ingest_league_csvs
from .llm import llm_plan_query, llm_select_tool
from .planning import (
    apply_default_league_to_plan,
    default_date_range,
    execute_plan,
    format_plan,
    infer_league_from_query,
    infer_league_from_teams,
    normalize_league_h2h_plan,
    plan_wants_table,
)
from .query_analysis import QueryContext, analyze_query


def tool_head_to_head(team1: str, team2: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> list[list[Any]]:
    rows = head_to_head_scores(team1, team2, start_date=start_date, end_date=end_date)
    return [list(r) for r in rows]


def tool_analyze_h2h(rows: Iterable[Any]) -> Dict[str, Any]:
    return analyze_h2h(rows)


def tool_season_table(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    league_name: Optional[str] = None,
) -> Dict[str, Any]:
    rows = season_matches(start_date=start_date, end_date=end_date, league_name=league_name)
    return build_season_table(rows)


def tool_league_h2h_all(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    league_name: Optional[str] = None,
    focus_team: Optional[str] = None,
) -> Dict[str, Any]:
    rows = season_matches(start_date=start_date, end_date=end_date, league_name=league_name)
    if not rows and league_name and focus_team:
        rows = season_matches(start_date=start_date, end_date=end_date, league_name=None)
        league_name = None
    result = build_league_h2h(rows, focus_team=focus_team)
    result["league_name"] = league_name
    return result


_LIVE_PATTERN = re.compile(r"\blive\b|\bin[- ]play\b|\b(playing|happening|going on) (right )?now\b")
_UPCOMING_PATTERN = re.compile(r"\b(next|upcoming|fixtures?|schedule[ds]?|when (do|does|is|are|will))\b")

NO_FIXTURE_DATA = (
    "No fixture data yet. Run the ingestion pipeline (python -m pipeline.consumer plus a producer) "
    "to load scheduled and live matches."
)


def _keyword_select_tool(user_query: str) -> Dict[str, Any]:
    q = user_query.lower()
    # Checked first: "when do Arsenal play against Chelsea next" is a fixture
    # question, not a head-to-head one.
    if _LIVE_PATTERN.search(q):
        return {"tool": "live_matches", "args": {}}
    if _UPCOMING_PATTERN.search(q):
        return {"tool": "upcoming_fixtures", "args": {}}
    wants_h2h = any(k in q for k in ["head-to-head", "head to head", "versus", "against", " vs ", " v "])
    wants_record = any(k in q for k in ["record", "form", "recent"])
    wants_table = any(k in q for k in ["table", "standings", "points", "season"])
    wants_league_h2h = any(
        k in q
        for k in [
            "all h2h",
            "all head to head",
            "league h2h",
            "every team",
            "all teams",
        ]
    )

    if wants_h2h:
        parts = re.split(r"\bvs\.?\b|\bv\.?\b|\bversus\b|\bagainst\b", user_query, flags=re.I)
        if len(parts) >= 2:
            t1 = parts[0].strip(" :,")
            t2 = " ".join(parts[1].strip().split()[:3]).strip(" :,")
            return {"tool": "head_to_head", "args": {"team1": t1, "team2": t2}}
        return {"tool": "head_to_head", "args": {}}

    if wants_league_h2h:
        return {"tool": "league_h2h_all", "args": {}}

    if wants_table:
        return {"tool": "season_table", "args": {}}

    if wants_record:
        tokens = user_query.strip().split()
        return {"tool": "team_record", "args": {"team": tokens[-1] if tokens else None}}

    return {"tool": "team_record", "args": {}}


def _enrich_args_with_context(
    tool: str, args: Dict[str, Any], context: QueryContext, user_query: str = ""
) -> Dict[str, Any]:
    updated = dict(args or {})
    if tool in ("upcoming_fixtures", "live_matches"):
        if not updated.get("team") and context.teams:
            updated["team"] = context.teams[0]
        if tool == "upcoming_fixtures" and not updated.get("opponent") and len(context.teams) >= 2:
            updated["opponent"] = context.teams[1]
        if not updated.get("league_name"):
            league = infer_league_from_query(user_query)
            if league:
                updated["league_name"] = league
    if tool == "head_to_head":
        if not updated.get("team1") and len(context.teams) >= 1:
            updated["team1"] = context.teams[0]
        if not updated.get("team2") and len(context.teams) >= 2:
            updated["team2"] = context.teams[1]
        if context.start_date and not updated.get("start_date"):
            updated["start_date"] = context.start_date
        if context.end_date and not updated.get("end_date"):
            updated["end_date"] = context.end_date
        if not updated.get("start_date") and not updated.get("end_date"):
            updated["start_date"], updated["end_date"] = default_date_range()
    if tool == "league_h2h_all":
        if not updated.get("focus_team") and len(context.teams) == 1:
            updated["focus_team"] = context.teams[0]
        if not updated.get("league_name"):
            updated["league_name"] = (
                infer_league_from_query(context.teams[0] if context.teams else "")
                or infer_league_from_teams(context.teams, DB_PATH)
                or DEFAULT_LEAGUE
            )
        if context.start_date and not updated.get("start_date"):
            updated["start_date"] = context.start_date
        if context.end_date and not updated.get("end_date"):
            updated["end_date"] = context.end_date
        if not updated.get("start_date") and not updated.get("end_date"):
            updated["start_date"], updated["end_date"] = default_date_range()
    if tool == "season_table":
        if not updated.get("league_name"):
            updated["league_name"] = (
                infer_league_from_query(context.teams[0] if context.teams else "")
                or infer_league_from_teams(context.teams, DB_PATH)
                or DEFAULT_LEAGUE
            )
        if context.start_date and not updated.get("start_date"):
            updated["start_date"] = context.start_date
        if context.end_date and not updated.get("end_date"):
            updated["end_date"] = context.end_date
        if not updated.get("start_date") and not updated.get("end_date"):
            updated["start_date"], updated["end_date"] = default_date_range()
    if tool == "team_record":
        if not updated.get("team") and context.teams:
            updated["team"] = context.teams[0]
    return updated


def run_custom_query(tool: str, **args: Any) -> Dict[str, Any]:
    """Manual override: directly call a tool with explicit args."""
    return _dispatch_tool(tool, args, user_query="<custom>")


def _dispatch_tool(tool: str, args: Dict[str, Any], user_query: str, db_file: str = DB_PATH) -> Dict[str, Any]:
    if tool in ("upcoming_fixtures", "live_matches"):
        now = datetime.now(timezone.utc)
        if not has_fixture_data(db_file):
            return {"tool": tool, "error": NO_FIXTURE_DATA, "args": args}
        if tool == "upcoming_fixtures":
            rows = upcoming_fixtures(
                team=args.get("team"),
                opponent=args.get("opponent") or args.get("team2"),
                league_name=args.get("league_name"),
                limit=int(args.get("limit") or 5),
                db_file=db_file,
                now=now,
            )
        else:
            rows = live_matches(team=args.get("team"), league_name=args.get("league_name"), db_file=db_file, now=now)
        return {
            "tool": tool,
            "result": rows,
            "args": args,
            "now_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    if tool == "head_to_head":
        t1 = args.get("team1") or args.get("home")
        t2 = args.get("team2") or args.get("away")
        if not t1 or not t2:
            return {"tool": "head_to_head", "error": "team1/team2 not identified", "args": args}
        rows = tool_head_to_head(t1, t2, start_date=args.get("start_date"), end_date=args.get("end_date"))
        return {
            "tool": "head_to_head",
            "result": rows,
            "analysis": tool_analyze_h2h(rows),
        }
    if tool == "team_record":
        team = args.get("team")
        if not team:
            return {"tool": "team_record", "error": "team not identified", "args": args}
        return {"tool": "team_record", "result": team_record(team)}
    if tool == "season_table":
        result = tool_season_table(
            start_date=args.get("start_date"),
            end_date=args.get("end_date"),
            league_name=args.get("league_name"),
        )
        return {"tool": "season_table", "result": result, "args": args}
    if tool == "league_h2h_all":
        result = tool_league_h2h_all(
            start_date=args.get("start_date"),
            end_date=args.get("end_date"),
            league_name=args.get("league_name"),
            focus_team=args.get("focus_team") or args.get("team"),
        )
        return {"tool": "league_h2h_all", "result": result, "args": args}
    if tool == "analyze_h2h":
        rows = args.get("rows") or []
        return {"tool": "analyze_h2h", "result": tool_analyze_h2h(rows), "rows": rows}
    return {"error": "unknown tool selected", "tool": tool, "args": args}


def run_agent_query(
    user_query: str,
    use_llm: bool = True,
    custom_selector: Optional[Dict[str, Any]] = None,
    db_file: str = DB_PATH,
    use_planner: bool = False,
    return_plan: bool = False,
) -> Dict[str, Any]:
    if not table_exists(db_file, TABLE_NAME):
        ingest_league_csvs(DATA_DIR, db_path=db_file, table_name=TABLE_NAME)
    teams = get_unique_teams(db_file)
    context = analyze_query(user_query, teams)
    if use_planner:
        plan = llm_plan_query(user_query) if use_llm else None
        if plan:
            inferred_league = infer_league_from_query(user_query) or infer_league_from_teams(context.teams, db_file) or DEFAULT_LEAGUE
            normalize_league_h2h_plan(plan, context, inferred_league)
            apply_default_league_to_plan(plan, inferred_league)
            if not plan_wants_table(user_query):
                steps = plan.get("plan", [])
                trimmed = []
                for i, step in enumerate(steps):
                    if step.get("call") == "build_season_table":
                        if i == len(steps) - 1:
                            continue
                    trimmed.append(step)
                plan["plan"] = trimmed
            planned = execute_plan(plan)
            if return_plan:
                planned["plan_text"] = format_plan(plan)
            planned["query"] = user_query
            return planned

    selector = custom_selector
    if selector is None:
        selector = llm_select_tool(user_query) if use_llm else None
    if selector is None:
        selector = _keyword_select_tool(user_query)

    tool = selector.get("tool")
    args = selector.get("args", {}) or {}
    args = _enrich_args_with_context(tool, args, context, user_query)
    result = _dispatch_tool(tool, args, user_query=user_query, db_file=db_file)
    result["query_context"] = {
        "teams": context.teams,
        "years": context.years,
        "start_date": context.start_date,
        "end_date": context.end_date,
    }
    return result
