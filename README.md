# FootyApp

FootyApp is a lightweight football analytics agent that can answer natural language questions over a local SQLite match database. It includes a Gradio UI for Hugging Face Spaces.

## Code Overview
The codebase is organized into small modules under `core/` and a thin UI layer:
- `core/config.py`: Centralized paths and defaults (data dir, DB path, default league).
- `core/ingest.py`: CSV ingestion and SQLite schema creation. Handles date normalization and batch inserts.
- `core/db.py`: Query helpers for common match retrieval (head-to-head, season matches, team record).
- `core/analysis.py`: Pure analysis helpers (head-to-head summaries, season table, league H2H aggregation).
- `core/query_analysis.py`: Lightweight NLP utilities to detect teams and years in queries.
- `core/llm.py`: LLM integration (tool selection, planning prompts, text answer generation).
- `core/planning.py`: Multi-step plan execution with argument resolution and defaults.
- `core/agent.py`: Orchestrates query handling (LLM planner, keyword fallback, tool dispatch).
- `core/summary.py`: Builds compact analysis payloads for LLM answer generation.
- `app.py`: Gradio UI for querying and displaying answers.
- `test.py`: Minimal CLI runner for quick local testing.
- `pipeline/`: Kafka ingestion pipeline that keeps the DB current from live data sources (see below).

## What’s Included
- `core/` modular library (ingest, DB queries, analysis, planner/agent, LLM utilities)
- `app.py` Gradio UI for HF Spaces
- `test.py` minimal CLI runner

## Setup
Install dependencies:
```
pip install -r requirements.txt
```

Make sure your GPT api key is in `config.json` with the OPENAI_API_KEY key.

## Build the SQLite DB from datasets
FootyApp expects the CSVs from the `datasets/football-datasets` repo to be available locally.

1) Clone the datasets repo:
```
git clone https://github.com/datasets/football-datasets
```

2) Place the datasets so the folder structure matches:
```
footyapp/
data/football-datasets/datasets/...
```

The default `DATA_DIR` in `core/config.py` is `../data/football-datasets/datasets`, so from inside `footyapp/` it resolves to:
```
../data/football-datasets/datasets
```

3) Build the SQLite DB (auto-ingests CSVs):
```
python test.py
```

This creates `match_db.sqlite3` in `footyapp/`.

## Live data: Kafka ingestion pipeline
The static CSVs stop at the end of 2024-25. The `pipeline/` package keeps the DB current by streaming matches from a data provider through Kafka into the same `matches` table the agent already queries.

```
 provider APIs ──► producer ──► Kafka topic "football.matches" ──► consumer ──► match_db.sqlite3
 (pluggable         fetch +       (compacted, keyed by               validate,      ├─ fixtures: every match, latest state
  sources)          normalize      source:match_id)                  map names      └─ matches:  finished matches (history)
                                                      └─ bad messages ─► "football.matches.dlq"
```

### Data sources
| Source | Access | What you get | Freshness | Status here |
|---|---|---|---|---|
| **football-data.org** | Official REST API, free token | Fixtures, live status, scores, half-time, referee for the top 5 leagues and a few more. 10 requests/min. No shots or cards on the free tier. | Live | Implemented. **Default; best for fixtures and results.** |
| **football-data.co.uk** | Public CSVs, no key | Every column the DB already has (shots, shots on target, corners, fouls, cards, referee) plus odds. It is where the original datasets come from. | A few times a week, results only | Implemented. **Best for backfill and full stats.** |
| **FotMob** | Unofficial website JSON | Richest data (xG, lineups, ratings, live stats) | Live | Implemented as **experimental**. The endpoints aren't documented and can change without notice, FotMob's terms don't allow reusing the data, and it now rejects requests without a signed header from its web app. The adapter doesn't try to get around that header, so expect 401/403 errors. |
| API-Football (api-sports.io) | Commercial API, free plan of 100 requests/day | Very broad coverage: events, lineups, player stats, odds | Live | Not implemented. A good paid upgrade. |
| Sportmonks | Commercial API | Similar to API-Football | Live | Not implemented |
| StatsBomb Open Data | Free JSON on GitHub | Event-level data for selected competitions | Historical only | Not implemented. Good for deep analysis, not live data. |
| Understat | Unofficial scraping | xG for the top 5 leagues | Daily | Not implemented. Has the same caveats as FotMob. |
| SofaScore | Unofficial | Similar to FotMob | Live | Not recommended. Heavy bot protection, same terms issue. |
| OpenLigaDB | Free open API | German leagues only | Live | Not implemented |

A sensible setup: run **football-data-co-uk** once to backfill the full-stat results, then keep **football-data-org** polling for new results. Both write to the same rows; see "Merging sources" below.

### Quick start
```
pip install -r requirements.txt
docker compose up -d                       # Kafka on localhost:9092, Kafka UI on http://localhost:8080
export FOOTBALL_DATA_ORG_TOKEN=...         # or put it in config.json; free at football-data.org

# terminal 1: sink (creates the topics if needed, runs until Ctrl-C)
python -m pipeline.consumer

# terminal 2: backfill last season with full stats, then poll the current season every 10 min
python -m pipeline.producer --source football-data-co-uk --season 2025-2026
python -m pipeline.producer --source football-data-org --loop --interval 600
```
Useful flags: `--leagues premier-league serie-a`, `--season 2026-2027` (the default is the current season), `--exit-when-idle 30` on the consumer to drain the topic and exit, and `--with-details` for per-match stats from FotMob.
Settings come from environment variables (`KAFKA_BOOTSTRAP_SERVERS`, `FOOTBALL_MATCHES_TOPIC`, `FOOTQA_DB_PATH`, ...); see `pipeline/config.py`.

### How it works
- **Message**: `pipeline/schema.py` `MatchRecord` is JSON with a `schema_version`. Stat keys use the DB column names (`FTHG`, `HS`, `HY`, ...), so the sink needs no mapping.
- **Topic**: `football.matches` is log-compacted and keyed by `source:match_id`. It keeps the latest version of every match, so a new consumer group (`--group`) can rebuild a DB from scratch.
- **Producer**: uses an idempotent producer (`acks=all`). In `--loop` mode it only re-publishes matches whose data changed since the last poll. It backs off on HTTP 429 and 5xx responses.
- **Consumer**: commits offsets manually, only after the SQLite transaction commits. A crash replays the batch, and because the upsert is idempotent, replays are harmless. Messages that fail validation go to `football.matches.dlq` with `error` and `origin` headers.
- **Sink** (`pipeline/sink.py`) writes two tables in one transaction:
  - `matches` gets **finished** matches only, because the analysis code expects a score. The first run adds the columns `season`, `source`, `source_match_id`, `kickoff_utc` and `updated_at`, and a unique index on `(league_name, Date, HomeTeam, AwayTeam)`. Existing rows are untouched.
  - `fixtures` holds the latest state of **every** match: scheduled, live (with the current score), finished, postponed or cancelled. It's keyed on `(league_name, season, HomeTeam, AwayTeam)`, because each pairing happens once per league season. A rescheduled match therefore moves to its new date instead of leaving a stale row behind. The newest fetch wins, so a replayed old message can't roll a match back, and a finished match never goes back to live because one source lags another.
- **Merging sources**: each column takes the newest non-null value, so a source without shots data never erases shots written by another source.
- **Team names** (`pipeline/teams.py`): each provider's names are mapped onto the names already in the DB ("Manchester United FC" → "Man United", "1. FC Köln" → "FC Koln"). It tries aliases first, then normalized exact matches, then a strict fuzzy match. A club it can't place, such as a newly promoted one, is stored under the source's short name and logged; add an alias for it if needed.

### Asking about upcoming and live games
Once `fixtures` has data, the agent has two more tools, `upcoming_fixtures` and `live_matches`, available to both the tool selector and the planner. For example:
- "When do Arsenal play next?"
- "Next match between Chelsea and Arsenal"
- "Upcoming Serie A fixtures"
- "Is Man City playing live?"

A match only counts as live within 4 hours of kick-off, so a game the pipeline stopped watching doesn't stay "live" forever. Answers are only as fresh as the last producer poll. Without the pipeline, these questions get a "No fixture data yet" message.

### Adding a source
Subclass `pipeline.sources.base.Source`: set `name` and `league_ids`, implement `fetch(league, season)` to yield `MatchRecord`s, and register the class in `pipeline/sources/__init__.py`.

### Tests
```
python -m pytest tests
```
Covers parsing each source (against sample payloads in `tests/fixtures`), team mapping, schema validation, the sink's upsert and merge rules for both tables, the upcoming and live queries, and how the agent routes fixture questions.

## Run
Ensure the database exists (auto-created on first run by ingesting CSVs):
```
python test.py
```

## Run Locally
Gradio app:
```
python app.py
```

CLI runner:
```
python test.py
```

## Hugging Face Spaces
If deploying from `footyapp/`, set:
- **App file**: `app.py`
- **Requirements file**: `requirements.txt`

If deploying from repo root, copy `app.py` and `requirements.txt` to the root.
