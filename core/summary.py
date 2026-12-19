from typing import Any, Dict


def build_llm_analysis_payload(query_result: Dict[str, Any]) -> Dict[str, Any]:
    tool = query_result.get("tool") if isinstance(query_result, dict) else None
    if tool == "head_to_head":
        return query_result.get("analysis") or {}
    if tool == "league_h2h_all":
        result = query_result.get("result", {})
        h2h_list = result.get("h2h_list", [])
        return {
            "pairs": result.get("pairs"),
            "matches": result.get("matches"),
            "focus_team": result.get("focus_team"),
            "league_name": result.get("league_name"),
            "h2h_list": h2h_list[:200],
        }
    if tool == "season_table":
        result = query_result.get("result", {})
        table = result.get("table", [])
        return {"teams": result.get("teams"), "matches": result.get("matches"), "table": table[:50]}
    if tool in ("upcoming_fixtures", "live_matches"):
        if query_result.get("error"):
            return {"error": query_result["error"]}
        return {
            "now_utc": query_result.get("now_utc"),
            "filters": query_result.get("args"),
            tool: query_result.get("result", []),
        }
    if tool == "team_record":
        return query_result.get("result") or {}
    if "analysis" in query_result:
        analysis = query_result.get("analysis")
        if isinstance(analysis, list):
            if all(item is None for item in analysis):
                return {"outputs": query_result.get("outputs", []), "plan": query_result.get("plan_text")}
            return analysis
        return analysis or {}
    return query_result
