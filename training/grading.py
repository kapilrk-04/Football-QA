"""Compare a model's skill calls with the gold calls from training/synth.py.

Two scores per question:
  tool_ok  the model called exactly the right set of skills (or none, when
           none was needed);
  args_ok  tool_ok, and every gold call has a matching predicted call.

Arguments are compared by meaning, not by text:
  * teams are resolved first ("man utd" == "Man United");
  * seasons are compared by starting year ("2003/04" == "2003-2004"), and a
    season may also be given as start_date/end_date inside that season;
  * head_to_head's two teams may come in either order.
A predicted argument the gold does not mention is fine when it cannot change
the answer much (limit, sort, a correct league...), but filters that change
which matches count (a season, venue, opponent...) must not be added.
"""
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.seasons import parse_season_start, season_bounds
from core.skills import SkillContext, SkillError

TEAM_KEYS = {"team", "team1", "team2", "opponent"}
# Extra arguments that change which matches are counted.
FILTER_KEYS = TEAM_KEYS | {"season", "start_date", "end_date", "as_of_date", "venue", "team_result", "referee", "min_margin", "min_total_goals", "league"}
NEUTRAL = (None, "", "all")
SEASON_SLACK_DAYS = 75  # season bounds are Jul-Jun; matches run Aug-May

Call = Tuple[str, Dict[str, Any]]


class Grader:
    def __init__(self, ctx: SkillContext):
        self.ctx = ctx
        self._team_cache: Dict[str, Optional[str]] = {}

    def team(self, name: Any) -> Optional[str]:
        if not isinstance(name, str):
            return None
        if name not in self._team_cache:
            try:
                self._team_cache[name] = self.ctx.resolve_team(name)
            except SkillError:
                self._team_cache[name] = None
        return self._team_cache[name]

    # -- single values -------------------------------------------------------

    def value_matches(self, key: str, pred: Any, spec: Any) -> bool:
        if isinstance(spec, dict) and "any_of" in spec:
            return any(self.value_matches(key, pred, option) for option in spec["any_of"])
        if spec is None:
            return pred in NEUTRAL
        if pred in (None, ""):
            return False
        if isinstance(spec, dict) and "year" in spec:
            return str(pred)[:4] == str(spec["year"])
        if key in TEAM_KEYS:
            resolved = self.team(pred)
            return resolved is not None and resolved == self.team(spec)
        if key == "season":
            try:
                return parse_season_start(str(pred)) == parse_season_start(str(spec))
            except ValueError:
                return False
        if key.endswith("_date"):
            return str(pred)[:10] == str(spec)[:10]
        if isinstance(spec, bool):
            return pred is spec
        if isinstance(spec, int):
            try:
                return int(pred) == spec
            except (TypeError, ValueError):
                return False
        return str(pred).strip().casefold() == str(spec).strip().casefold()

    # -- whole calls ---------------------------------------------------------

    def call_matches(self, pred: Call, gold: Dict[str, Any]) -> bool:
        name, args = pred
        if name != gold["name"]:
            return False
        gold_args = dict(gold["args"])
        args = dict(args or {})

        if name == "head_to_head" and {"team1", "team2"} <= gold_args.keys():
            want = {self.team(gold_args.pop("team1")), self.team(gold_args.pop("team2"))}
            got = {self.team(args.pop("team1", None)), self.team(args.pop("team2", None))}
            if want != got:
                return False

        if args.get("season"):
            # The skills ignore start_date/end_date when a season is given
            # (SkillContext.date_range), so extra dates change nothing.
            if "start_date" not in gold_args:
                args.pop("start_date", None)
            if "end_date" not in gold_args:
                args.pop("end_date", None)
        elif "season" in gold_args and (args.get("start_date") or args.get("end_date")):
            if not self._dates_cover_season(args, gold_args.pop("season")):
                return False
            args.pop("start_date", None)
            args.pop("end_date", None)

        if args.get("as_of_date") and "as_of_date" not in gold_args and gold_args.get("season"):
            # "As of" a date after the season ended is the full season.
            season = gold_args["season"]
            season = season["any_of"][0] if isinstance(season, dict) else season
            if season and str(args["as_of_date"])[:10] >= season_bounds(season)[1]:
                args.pop("as_of_date")

        for key, spec in gold_args.items():
            if not self.value_matches(key, args.get(key), spec):
                return False
        for key, value in args.items():
            if key in gold_args or key not in FILTER_KEYS or value in NEUTRAL:
                continue
            if key == "league" and self._league_is_harmless(value, gold):
                continue
            return False
        return True

    def _dates_cover_season(self, args: Dict[str, Any], spec: Any) -> bool:
        from datetime import date

        seasons = spec["any_of"] if isinstance(spec, dict) and "any_of" in spec else [spec]
        for season in seasons:
            if season is None:
                continue
            start, end = (date.fromisoformat(d) for d in season_bounds(season))
            try:
                got_start = date.fromisoformat(str(args.get("start_date"))[:10])
                got_end = date.fromisoformat(str(args.get("end_date"))[:10])
            except ValueError:
                continue
            if abs((got_start - start).days) <= SEASON_SLACK_DAYS and abs((got_end - end).days) <= SEASON_SLACK_DAYS:
                return True
        return False

    def _league_is_harmless(self, league: Any, gold: Dict[str, Any]) -> bool:
        """An unrequested league filter is fine when it is the league the gold
        call's teams play in (the model just added context)."""
        teams = [self.team(v) for k, v in gold["args"].items() if k in TEAM_KEYS and isinstance(v, str)]
        if not teams:
            return False
        rows = self.ctx.query(
            "SELECT DISTINCT league_name AS l FROM matches WHERE HomeTeam IN (%s)" % ",".join("?" * len(teams)),
            tuple(teams),
        )
        return league in {r["l"] for r in rows}

    def grade(self, predicted: Sequence[Call], gold: List[Dict[str, Any]]) -> Dict[str, Any]:
        pred_names = {name for name, _ in predicted}
        gold_names = {g["name"] for g in gold}
        tool_ok = pred_names == gold_names
        unmatched = list(predicted)
        matched_all = True
        for g in gold:
            hit = next((p for p in unmatched if self.call_matches(p, g)), None)
            if hit is None:
                matched_all = False
                break
            unmatched.remove(hit)
        return {"tool_ok": tool_ok, "args_ok": tool_ok and matched_all}

    def grade_item(self, predicted: Sequence[Call], item: Dict[str, Any]) -> Dict[str, Any]:
        """Best grade over the item's gold calls and its alternatives."""
        grades = [self.grade(predicted, gold) for gold in [item["gold"], *item.get("alt_gold", [])]]
        return max(grades, key=lambda g: (g["args_ok"], g["tool_ok"]))
