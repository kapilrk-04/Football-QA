---
name: match_search
description: >
  Find individual matches by team, opponent, league, period, result, goals or
  winning margin, sorted by date, total goals or margin. Use for "biggest
  win", "highest-scoring game", "last time X beat Y", "all 5-0s in 2010", or
  any question about specific matches.
examples:
  - Liverpool's biggest ever win
  - When did Arsenal last beat Chelsea away?
  - Highest-scoring Bundesliga games of 2021-2022
---
- `team_result` (win/draw/loss) is from `team`'s point of view and needs `team`.
- `venue` is from `team`'s point of view.
- For "last time ..." questions use sort "recent" and limit 1.
