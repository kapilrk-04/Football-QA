---
name: upcoming_fixtures
description: >
  Scheduled matches from now on, soonest first, optionally for one team, a
  pairing of two teams, or one league. Use for "when do X play next", "next
  match between X and Y", "fixtures this weekend".
examples:
  - When do Arsenal play next?
  - Next Milan derby
  - Bundesliga fixtures
---
- Kick-off times are UTC. Convert only if the user gave a time zone.
- The schedule is refreshed once a day (`data_updated_at`), so very recent
  changes such as a postponement announced today may be missing.
- No fixtures for a team can mean the season has ended or the data isn't loaded yet.
