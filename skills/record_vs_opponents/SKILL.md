---
name: record_vs_opponents
description: >
  One team's record against every opponent it has played, one row per
  opponent. Use for "who do X beat most often", "X's bogey team", or "X's
  record against each team in 2015-2016".
examples:
  - Which team has Chelsea lost to most often?
  - Bayern Munich's record against every Bundesliga side since 2010
---
- Rows are sorted by `sort_by`; opponents with fewer than `min_matches` meetings are left out.
- For just one opponent, head_to_head gives more detail.
