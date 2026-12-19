---
name: team_stats
description: >
  A team's per-game match statistics over a period, for and against: goals,
  shots, shots on target, corners, fouls, yellow and red cards, plus shot
  accuracy and conversion. Use for questions about how many shots, cards or
  corners a team averages, or how attacking or dirty they are.
examples:
  - How many shots per game did Man City average in 2022-2023?
  - Which gets more yellow cards, Atletico home or away?
---
- Detailed stats exist from 2000-01 (Premier League, Bundesliga) and 2005-06
  (La Liga, Serie A, Ligue 1). Older matches count toward goals but not shots
  or cards; `matches_with_stats` says how many games the averages use.
- Without a season this is the latest season with data.
