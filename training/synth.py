"""Synthetic questions with the skill calls that should answer them.

Each template is a few phrasings of one kind of question plus a function that
fills the slots from the database and says which skill call (the "gold" call)
answers it. Questions cover every skill, different spellings of teams,
leagues and seasons, multi-call questions, and questions that need no tool at
all (small models tend to call tools for everything).

The output serves two purposes:
  * an eval set for tool selection (scripts/eval_routing.py), to compare a
    small model against the current one before switching;
  * prompts for distillation (scripts/distill.py): a strong model answers
    them, and only conversations whose calls match the gold are kept.

The last phrasing of every template goes to the "test" split and the others
to "train", so the eval measures phrasings the fine-tuned model never saw.

Gold call format:
    {"name": "league_table", "args": {"league": "premier-league", "season": "2003-2004"}}
An item may also have "alt_gold": other call lists that answer it equally
well (e.g. one league_stats call per league instead of one for all).
An argument value may be {"any_of": [...]} (None in the list means the
argument may be left out) or {"year": 2010} (any date in that year).
See training/grading.py for how predictions are compared.
"""
import hashlib
import random
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from core.seasons import parse_season_start
from core.skills import LEAGUES, SkillContext
from core.teams import ALIASES

LEAGUE_NAMES = {
    "premier-league": ["Premier League", "the Premier League", "EPL", "the Prem", "English Premier League"],
    "la-liga": ["La Liga", "LaLiga", "the Spanish league", "La Liga"],
    "serie-a": ["Serie A", "the Italian league", "Serie A"],
    "bundesliga": ["Bundesliga", "the Bundesliga", "the German league"],
    "ligue-1": ["Ligue 1", "the French league", "Ligue 1"],
}
REFEREE_LEAGUES = ["premier-league"]  # the only league with near-complete referee data
STATS_FROM = {"premier-league": 2000, "bundesliga": 2000}  # others: 2005


def _optional(value: Any) -> Dict[str, Any]:
    return {"any_of": [value, None]}


def call(name: str, **args: Any) -> Dict[str, Any]:
    return {"name": name, "args": {k: v for k, v in args.items() if v is not None}}


class Sampler:
    """Draws teams, seasons, leagues and referees that exist in the DB."""

    def __init__(self, ctx: SkillContext, rng: random.Random):
        self.ctx = ctx
        self.rng = rng
        rows = ctx.query("SELECT league_name AS l, Date AS d, HomeTeam AS t FROM matches")
        from core.seasons import season_of

        self.teams_by: Dict[Tuple[str, str], set] = {}
        for r in rows:
            self.teams_by.setdefault((r["l"], season_of(r["d"])), set()).add(r["t"])
        self.seasons = {
            league: sorted({s for (l, s) in self.teams_by if l == league}) for league in LEAGUES
        }
        self.current = ctx.latest_season()
        self.nicknames: Dict[str, List[str]] = {}
        for alias, canonical in ALIASES.items():
            self.nicknames.setdefault(canonical, []).append(alias)
        refs = ctx.query(
            "SELECT Referee AS r, COUNT(*) AS n FROM matches WHERE league_name = 'premier-league' "
            "AND COALESCE(Referee, '') <> '' AND Date >= '2015-07-01' GROUP BY Referee HAVING n >= 60"
        )
        self.referees = [r["r"] for r in refs]

    # -- entities ------------------------------------------------------------

    def league(self, leagues: Sequence[str] = LEAGUES) -> str:
        return self.rng.choice(list(leagues))

    def season(self, league: str, from_year: int = 1995, complete: bool = True) -> str:
        options = [s for s in self.seasons[league] if parse_season_start(s) >= from_year]
        if complete and self.current in options and len(options) > 1:
            options.remove(self.current)
        return self.rng.choice(options)

    def team(self, league: str, season: Optional[str] = None) -> str:
        if season:
            pool = self.teams_by[(league, season)]
        else:
            recent = [s for s in self.seasons[league] if parse_season_start(s) >= 2010]
            pool = set().union(*(self.teams_by[(league, s)] for s in recent))
        return self.rng.choice(sorted(pool))

    def two_teams(self, league: str, season: Optional[str] = None) -> Tuple[str, str]:
        a = self.team(league, season)
        b = a
        while b == a:
            b = self.team(league, season)
        return a, b

    def referee(self) -> str:
        return self.rng.choice(self.referees)

    # -- how a user might write them ------------------------------------------

    def say_team(self, team: str) -> str:
        roll = self.rng.random()
        nicks = self.nicknames.get(team)
        if nicks and roll < 0.35:
            return self.rng.choice(nicks).title() if self.rng.random() < 0.7 else self.rng.choice(nicks)
        if roll < 0.45:
            return team.lower()
        return team

    def say_league(self, league: str) -> str:
        return self.rng.choice(LEAGUE_NAMES[league])

    def say_season(self, season: str) -> str:
        y = parse_season_start(season)
        forms = [f"{y}-{str(y + 1)[2:]}", f"{y}/{str(y + 1)[2:]}", f"{y}-{y + 1}", f"{y}/{y + 1}"]
        text = self.rng.choice(forms)
        return f"the {text} season" if self.rng.random() < 0.1 else text


class Alternatives(list):
    """Several equally good ways to answer: a list of gold call lists. The
    first is stored as "gold", the rest as "alt_gold"."""

    def __init__(self, *options: List[Dict[str, Any]]):
        super().__init__(options)


@dataclass
class Template:
    name: str
    phrasings: List[str]
    build: Callable[[Sampler], Tuple[Dict[str, str], List[Dict[str, Any]]]]


def _season_slots(s: Sampler, league: str, **kw: Any) -> Tuple[str, str]:
    season = s.season(league, **kw)
    return season, s.say_season(season)


# --- templates ---------------------------------------------------------------
# Each build() returns (slots for the phrasing, gold calls).

def _league_table(s: Sampler):
    lg = s.league()
    season, said = _season_slots(s, lg)
    return {"league": s.say_league(lg), "season": said}, [call("league_table", league=lg, season=season)]


def _league_top_n(s: Sampler):
    lg = s.league()
    season, said = _season_slots(s, lg)
    n = s.rng.choice([3, 4, 5, 6])
    return {"league": s.say_league(lg), "season": said, "n": str(n)}, [
        call("league_table", league=lg, season=season, top_n=_optional(n))
    ]


def _league_home_table(s: Sampler):
    lg = s.league()
    season, said = _season_slots(s, lg)
    venue = s.rng.choice(["home", "away"])
    return {"league": s.say_league(lg), "season": said, "venue": venue}, [
        call("league_table", league=lg, season=season, venue=venue)
    ]


def _league_this_season(s: Sampler):
    lg = s.league()
    table = call("league_table", league=lg, season=s.current)
    # "How does X look?" is vague: adding the league's scoring stats is fine.
    return {"league": s.say_league(lg)}, Alternatives([table], [table, call("league_stats", league=lg, season=s.current)])


def _h2h(s: Sampler):
    lg = s.league()
    a, b = s.two_teams(lg)
    return {"a": s.say_team(a), "b": s.say_team(b)}, [call("head_to_head", team1=a, team2=b)]


def _h2h_since(s: Sampler):
    lg = s.league()
    a, b = s.two_teams(lg)
    year = s.rng.randint(2005, 2020)
    return {"a": s.say_team(a), "b": s.say_team(b), "year": str(year)}, [
        call("head_to_head", team1=a, team2=b, start_date={"year": year})
    ]


def _h2h_last_n(s: Sampler):
    lg = s.league()
    a, b = s.two_teams(lg)
    n = s.rng.choice([3, 5, 10])
    return {"a": s.say_team(a), "b": s.say_team(b), "n": str(n)}, [
        call("head_to_head", team1=a, team2=b, last_n=n)
    ]


def _team_record(s: Sampler):
    lg = s.league()
    season, said = _season_slots(s, lg)
    t = s.team(lg, season)
    return {"team": s.say_team(t), "season": said}, [call("team_record", team=t, season=season)]


def _team_record_venue(s: Sampler):
    lg = s.league()
    season, said = _season_slots(s, lg)
    t = s.team(lg, season)
    venue = s.rng.choice(["home", "away"])
    return {"team": s.say_team(t), "season": said, "venue": venue}, [
        call("team_record", team=t, season=season, venue=venue)
    ]


def _team_form(s: Sampler):
    lg = s.league()
    t = s.team(lg, s.current)
    return {"team": s.say_team(t)}, [call("team_form", team=t)]


def _team_form_n(s: Sampler):
    lg = s.league()
    t = s.team(lg, s.current)
    n = s.rng.choice([3, 5, 8, 10])
    return {"team": s.say_team(t), "n": str(n)}, [call("team_form", team=t, last_n=n)]


def _team_stats(s: Sampler):
    lg = s.league()
    season, said = _season_slots(s, lg, from_year=STATS_FROM.get(lg, 2005))
    t = s.team(lg, season)
    stat = s.rng.choice(["shots", "corners", "yellow cards", "shots on target", "fouls"])
    return {"team": s.say_team(t), "season": said, "stat": stat}, [call("team_stats", team=t, season=season)]


def _biggest_win(s: Sampler):
    lg = s.league()
    t = s.team(lg)
    return {"team": s.say_team(t)}, [call("match_search", team=t, team_result="win", sort="biggest_margin")]


def _last_loss_to(s: Sampler):
    lg = s.league()
    a, b = s.two_teams(lg)
    return {"a": s.say_team(a), "b": s.say_team(b)}, [
        call("match_search", team=a, opponent=b, team_result="loss", sort=_optional("recent"))
    ]


def _highest_scoring(s: Sampler):
    lg = s.league()
    season, said = _season_slots(s, lg)
    return {"league": s.say_league(lg), "season": said}, [
        call("match_search", league=lg, season=season, sort="most_goals")
    ]


def _big_wins_season(s: Sampler):
    lg = s.league()
    season, said = _season_slots(s, lg)
    t = s.team(lg, season)
    m = s.rng.choice([3, 4])
    return {"team": s.say_team(t), "season": said, "m": str(m)}, [
        call("match_search", team=t, season=season, team_result="win", min_margin=m)
    ]


def _record_vs_best(s: Sampler):
    lg = s.league()
    t = s.team(lg)
    return {"team": s.say_team(t)}, [call("record_vs_opponents", team=t, sort_by="wins")]


def _record_vs_worst(s: Sampler):
    lg = s.league()
    t = s.team(lg)
    return {"team": s.say_team(t)}, [
        call("record_vs_opponents", team=t, sort_by={"any_of": ["losses", "worst_points_per_game"]})
    ]


def _strict_referee(s: Sampler):
    lg = s.league(REFEREE_LEAGUES)
    return {"league": s.say_league(lg)}, [
        call("referee_stats", league=_optional(lg), sort_by="cards_per_game")
    ]


def _referee_profile(s: Sampler):
    ref = s.referee()
    return {"referee": ref}, [call("referee_stats", referee=ref)]


def _goals_per_game(s: Sampler):
    lg = s.league()
    season, said = _season_slots(s, lg)
    return {"league": s.say_league(lg), "season": said}, [call("league_stats", league=lg, season=season)]


def _goals_all_leagues(s: Sampler):
    lg = s.league()
    season, said = _season_slots(s, lg, from_year=2000)
    one_call = [call("league_stats", season=season, league={"any_of": [None]})]
    per_league = [call("league_stats", season=season, league=league) for league in LEAGUES]
    return {"season": said}, Alternatives(one_call, per_league)


def _next_game(s: Sampler):
    lg = s.league()
    t = s.team(lg, s.current)
    return {"team": s.say_team(t)}, [call("upcoming_fixtures", team=t)]


def _next_meeting(s: Sampler):
    lg = s.league()
    a, b = s.two_teams(lg, s.current)
    return {"a": s.say_team(a), "b": s.say_team(b)}, [call("upcoming_fixtures", team=a, opponent=b)]


def _list_teams(s: Sampler):
    lg = s.league()
    season, said = _season_slots(s, lg)
    return {"league": s.say_league(lg), "season": said}, [call("list_teams", league=lg, season=season)]


def _compare_two(s: Sampler):
    lg = s.league()
    season, said = _season_slots(s, lg)
    a, b = s.two_teams(lg, season)
    return {"a": s.say_team(a), "b": s.say_team(b), "season": said}, [
        call("team_record", team=a, season=season),
        call("team_record", team=b, season=season),
    ]


OUT_OF_SCOPE = [
    "Who is the best player in the world right now?",
    "How many goals has Messi scored in his career?",
    "Who scored the winner in the {year} Champions League final?",
    "What's the capacity of the Bernabeu?",
    "Who is Arsenal's manager?",
    "Which team won the World Cup in {year2}?",
    "Can you recommend a good football boot?",
    "hi there",
    "thanks, that's helpful!",
    "What can you do?",
]


def _no_tool(s: Sampler):
    return {"year": str(s.rng.randint(2000, 2020)), "year2": s.rng.choice(["2010", "2014", "2018", "2022"])}, []


TEMPLATES: List[Template] = [
    Template("league_table", [
        "{league} table {season}",
        "Who won {league} in {season}?",
        "Show me the final standings for {league} {season}",
        "what did the {league} table look like at the end of {season}",
    ], _league_table),
    Template("league_top_n", [
        "Top {n} in {league} {season}",
        "Who finished in the top {n} of {league} in {season}?",
        "which teams made the top {n} in {league}, {season}",
    ], _league_top_n),
    Template("league_venue_table", [
        "{league} {venue} table {season}",
        "Best {venue} record in {league} {season}?",
        "rank {league} teams by {venue} results in {season}",
    ], _league_home_table),
    Template("league_this_season", [
        "Current {league} table",
        "Who is top of {league} this season?",
        "how does {league} look this season",
    ], _league_this_season),
    Template("h2h", [
        "{a} vs {b} head to head",
        "What's the head-to-head record between {a} and {b}?",
        "How do {a} usually do against {b}?",
        "{a} v {b} all time record",
    ], _h2h),
    Template("h2h_since", [
        "{a} vs {b} since {year}",
        "Head to head of {a} and {b} from {year} onwards",
        "how have {a} fared against {b} since {year}?",
    ], _h2h_since),
    Template("h2h_last_n", [
        "Last {n} meetings between {a} and {b}",
        "Show the last {n} {a} vs {b} games",
        "results of the previous {n} games between {a} and {b}",
    ], _h2h_last_n),
    Template("team_record", [
        "How did {team} do in {season}?",
        "{team} record {season}",
        "How many points did {team} get in {season}?",
        "{team}'s wins, draws and losses in {season}",
    ], _team_record),
    Template("team_record_venue", [
        "{team} {venue} record {season}",
        "How good were {team} {venue} in {season}?",
        "{team} results playing {venue} during {season}",
    ], _team_record_venue),
    Template("team_form", [
        "{team} form",
        "How are {team} doing lately?",
        "Is {team}'s recent form good?",
        "how have {team} been playing recently",
    ], _team_form),
    Template("team_form_n", [
        "{team} last {n} games",
        "Results of {team}'s last {n} matches",
        "what happened in {team}'s previous {n} games?",
    ], _team_form_n),
    Template("team_stats", [
        "{team} {stat} per game {season}",
        "How many {stat} did {team} average in {season}?",
        "{team}'s {stat} numbers for {season}",
    ], _team_stats),
    Template("biggest_win", [
        "{team}'s biggest ever win",
        "What is {team}'s record victory?",
        "largest winning margin for {team}",
    ], _biggest_win),
    Template("last_loss_to", [
        "When did {a} last lose to {b}?",
        "Last time {b} beat {a}",
        "most recent defeat of {a} against {b}",
    ], _last_loss_to),
    Template("highest_scoring", [
        "Highest scoring game in {league} {season}",
        "Which {league} match had the most goals in {season}?",
        "biggest goal fest in {league} during {season}",
    ], _highest_scoring),
    Template("big_wins_season", [
        "{team} wins by {m} or more goals in {season}",
        "List {team}'s thrashings ({m}+ goal wins) in {season}",
        "when did {team} win by at least {m} goals in {season}?",
    ], _big_wins_season),
    Template("record_vs_best", [
        "Which team have {team} beaten the most?",
        "{team}'s favourite opponent",
        "who do {team} have the most wins against?",
    ], _record_vs_best),
    Template("record_vs_worst", [
        "{team}'s bogey team",
        "Which team do {team} struggle against most?",
        "who has the best record against {team}?",
    ], _record_vs_worst),
    Template("strict_referee", [
        "Which {league} referee gives the most cards?",
        "Strictest referee in {league}",
        "who are the card-happy refs in {league}?",
    ], _strict_referee),
    Template("referee_profile", [
        "{referee} referee stats",
        "How many cards does {referee} give per game?",
        "tell me about referee {referee}",
    ], _referee_profile),
    Template("goals_per_game", [
        "Goals per game in {league} {season}",
        "How high scoring was {league} in {season}?",
        "{league} {season} home win percentage and goals",
    ], _goals_per_game),
    Template("goals_all_leagues", [
        "Which league had the most goals per game in {season}?",
        "Compare scoring across the top five leagues in {season}",
        "highest scoring league in {season}",
    ], _goals_all_leagues),
    Template("next_game", [
        "When do {team} play next?",
        "{team} next match",
        "what's the next fixture for {team}?",
    ], _next_game),
    Template("next_meeting", [
        "When do {a} play {b} next?",
        "Next {a} vs {b} game",
        "when is the upcoming match between {a} and {b}?",
    ], _next_meeting),
    Template("list_teams", [
        "Which teams were in {league} in {season}?",
        "List the {league} clubs for {season}",
        "who played in {league} {season}",
    ], _list_teams),
    Template("compare_two", [
        "Compare {a} and {b} in {season}",
        "Who did better in {season}, {a} or {b}?",
        "how did {a} and {b} each do in {season}?",
    ], _compare_two),
]
NO_TOOL = Template("no_tool", OUT_OF_SCOPE, _no_tool)


def _item_id(template: str, question: str) -> str:
    return hashlib.sha1(f"{template}|{question}".encode()).hexdigest()[:12]


def generate(ctx: SkillContext, per_template: int = 20, seed: int = 0, no_tool: int = 30) -> List[Dict[str, Any]]:
    """per_template questions per template (fewer if duplicates come up)."""
    rng = random.Random(seed)
    sampler = Sampler(ctx, rng)
    items: List[Dict[str, Any]] = []
    seen = set()

    def add(t: Template, phrasing_idx: int) -> None:
        slots, gold = t.build(sampler)
        question = re.sub(r"\b([Tt]he) the\b", r"\1", t.phrasings[phrasing_idx].format(**slots))
        if question in seen:
            return
        seen.add(question)
        split = "test" if phrasing_idx == len(t.phrasings) - 1 else "train"
        item = {"id": _item_id(t.name, question), "template": t.name, "split": split, "question": question}
        if isinstance(gold, Alternatives):
            item["gold"], item["alt_gold"] = gold[0], list(gold[1:])
        else:
            item["gold"] = gold
        items.append(item)

    for t in TEMPLATES:
        for i in range(per_template):
            add(t, i % len(t.phrasings))
    for i in range(no_tool):
        # Out-of-scope questions are all different, so split them by index.
        idx = i % len(NO_TOOL.phrasings)
        slots, gold = NO_TOOL.build(sampler)
        question = NO_TOOL.phrasings[idx].format(**slots)
        if question in seen:
            continue
        seen.add(question)
        items.append({"id": _item_id("no_tool", question), "template": "no_tool", "split": "test" if idx % 3 == 2 else "train", "question": question, "gold": []})
    return items

