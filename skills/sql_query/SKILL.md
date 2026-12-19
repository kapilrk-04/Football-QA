---
name: sql_query
description: >
  Run one read-only SQL SELECT against the match database. Use only when no
  other skill can answer: unusual aggregations, comparisons across many teams
  or seasons, or questions about half-time scores. Returns at most 200 rows.
examples:
  - Which team came from behind at half-time to win most often in 2015-2016?
  - Teams that never drew at home in a season
---
SQLite. Tables:

`matches`: one row per finished league match, 1993 to now.
- `Date` (TEXT, YYYY-MM-DD), `league_name` ('premier-league', 'la-liga',
  'serie-a', 'bundesliga', 'ligue-1'), `HomeTeam`, `AwayTeam`
- `FTHG`, `FTAG` full-time goals; `FTR` result 'H', 'D' or 'A'
- `HTHG`, `HTAG`, `HTR` half-time equivalents
- `HS`/`AS` shots, `HST`/`AST` shots on target, `HC`/`AC` corners, `HF`/`AF`
  fouls, `HY`/`AY` yellow cards, `HR`/`AR` red cards, `Referee`. These are ''
  (empty) for older matches: wrap them in NULLIF(col, '').
  `AS` is an SQL keyword: write it as "AS" (double quotes).
- `season` ('2025-2026') is only set on rows added by the ingestion pipeline;
  derive seasons from `Date` instead. A season runs July to June, except
  that 2019-20 ran until 9 August 2020 and 2020-21 started on 10 August 2020.

`fixtures`: latest state of each match from the pipeline (current seasons
only): `league_name`, `season`, `HomeTeam`, `AwayTeam`, `Date`, `kickoff_utc`,
`status` ('SCHEDULED', 'FINISHED', 'POSTPONED', 'CANCELLED'), `FTHG`, `FTAG`.

Team names are the database's own short forms ('Man United', 'Nott'm Forest',
'Ath Madrid'); use list_teams to check spellings.
