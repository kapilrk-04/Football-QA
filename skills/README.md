# Skills

Every folder here is one capability the agent can use. When the app starts,
`core/skills.py` loads them all and offers each one to the model as a tool.
To add a capability, add a folder; no other file needs to change.

| Skill | Answers |
|---|---|
| `head_to_head` | Past results between two teams |
| `team_record` | W/D/L, goals and points over a period, home or away |
| `team_form` | Last N results and a form string, optionally as of a date |
| `league_table` | Standings for a season, as of a date, or home/away only |
| `record_vs_opponents` | One team's record against every opponent |
| `team_stats` | Per-game shots, shots on target, corners, fouls and cards, for and against |
| `match_search` | Specific matches: biggest wins, highest-scoring games, "last time X beat Y" |
| `referee_stats` | Referee rankings and records, including a team's record under a referee |
| `league_stats` | League-wide goals, home advantage, BTTS and over-2.5 rates, cards |
| `upcoming_fixtures` | Scheduled matches (needs the ingestion pipeline) |
| `list_teams` | Exact team names for a league and season |
| `sql_query` | Read-only SQL fallback for anything else |

## Anatomy of a skill

```
skills/team_form/
  SKILL.md   what the model reads
  skill.py   what runs
```

**SKILL.md** has YAML front matter followed by guidance:

```markdown
---
name: team_form          # must equal the folder name
description: >
  What the skill answers and when to use it. This text goes into the tool
  definition, so it decides whether the model picks this skill. Say when
  another skill is the better choice.
examples:
  - What's Arsenal's recent form?
---
Guidance returned to the model together with the skill's first result in a
turn: data caveats, what the fields mean, how to phrase the answer.
```

**skill.py** defines `PARAMETERS` (a JSON schema) and `run(ctx, **args)`:

```python
from core.skills import PERIOD_PARAMS, team_param

PARAMETERS = {
    "type": "object",
    "properties": {"team": team_param(), **PERIOD_PARAMS},
    "required": ["team"],
}

def run(ctx, team, season=None, start_date=None, end_date=None):
    start, end, period = ctx.date_range(season, start_date, end_date)
    rows = ctx.query("SELECT ... WHERE Date >= ? ...", (...))
    return {"team": team, "period": period, ...}
```

The registry does the following before `run` is called:
- Rejects unknown arguments and missing required ones.
- Coerces types and checks enums, dates and seasons.
- Maps every parameter made with `team_param()` onto the DB's team name
  ("Manchester United" → "Man United"). An unknown team becomes an error with
  suggestions, which the model uses to retry.

Anything `run` raises becomes an `{"error": ...}` result the model can see and
react to, so a bug in one skill never crashes the chat. Raise
`core.skills.SkillError` for problems the model should fix (a bad combination
of arguments, no data for the period).

`ctx` (a `SkillContext`) provides:
- `query(sql, params)`: rows as dicts.
- `date_range(season, start, end, default)`: dates plus a readable period label.
- `latest_season(league)`
- `resolve_team(name, league)`
- `table_exists(name)`
- `now`: UTC time.

Shared parameter definitions live in `core/skills.py`: `team_param`,
`LEAGUE_PARAM`, `SEASON_PARAM`, `PERIOD_PARAMS` and `VENUE_PARAM`.

## Conventions

- **Keep results small.** Return summaries and cap lists with a `limit` or
  `last_n` parameter. Results over 16k characters are truncated before the
  model sees them.
- **Always return the period** the numbers cover, so the answer can state it.
- **Stat columns** (`HS`, `HY`, `Referee`...) are `''` for older matches: use
  `NULLIF(col, '')`. `AS` (away shots) is an SQL keyword: quote it as `"AS"`.
- **Descriptions should separate skills.** If two skills could answer a
  question, each description should say which questions belong to the other.

## Adding a skill

1. `cp -r skills/_template skills/<name>` and set `name:` in SKILL.md to `<name>`.
2. Write the description, `PARAMETERS` and `run`.
3. Add a test in `tests/test_skills.py` that checks a known historical result,
   and a question for it in `scripts/smoke_cases.yaml`.
4. Restart the app. The skill shows up in the tool list and in keyword mode's
   trace. Keyword mode (no API key) only routes to the skills listed in
   `ROUTES` in `core/agent.py`.
