# FootyApp

FootyApp answers natural-language questions about the top five European football leagues: results, tables, head-to-heads, team and referee stats, and upcoming fixtures. It runs as a Gradio web app backed by a SQLite database. A Kafka ingestion pipeline refreshes that database every 24 hours.

```
                 ┌──────────── server (docker compose) ─────────────────────────────┐
 football-data   │ scheduler ──► Kafka ──► consumer ──► SQLite (volume) ◄── app      │◄── users
 .co.uk / .org ──┼► (daily)     topic      (upsert)                         Gradio   │    :7860
                 │                                                          + agent  │
                 └───────────────────────────────────────────────────────────┬──────┘
                              OpenRouter (default), OpenAI or self-hosted ◄──┘ tool calls
```

## Code overview
- `app.py`: the Gradio chat UI. Supports follow-up questions and shows which skills answered each one.
- `skills/`: one folder per capability the agent can use (see [skills/README.md](skills/README.md)).
- `core/agent.py`: the agent. With a model configured it runs a tool-calling loop over the skills. Without one it routes by keywords and renders the raw result.
- `core/skills.py`: loads `skills/`, builds the tool definitions, and validates arguments, including mapping team names onto the DB's names.
- `core/teams.py`: team-name mapping ("Manchester United FC" → "Man United"), shared by the agent and the pipeline.
- `core/llm.py`: model client setup: OpenRouter by default, OpenAI, or any OpenAI-compatible server (vLLM, Ollama, llama.cpp...).
- `core/traces.py`: optional logging of conversations and thumbs up/down, as fine-tuning data.
- `training/`: the path to a fine-tuned small model: synthetic questions, a tool-selection eval, distillation and LoRA training (see [training/README.md](training/README.md)).
- `core/db.py`, `core/analysis.py`, `core/query_analysis.py`: query and analysis helpers.
- `core/ingest.py`: builds the DB from the original CSV datasets.
- `pipeline/`: the Kafka ingestion pipeline, including the daily `scheduler` (see below).
- `Dockerfile`, `docker-compose.yml`: the server stack.

## Asking questions: the agent and its skills
Each folder in `skills/` is one tool, with a `SKILL.md` the model reads and a `skill.py` that runs. The agent sends the user's question plus every skill's description to the model. The model then:
- calls one or more skills, in parallel or in sequence;
- sees errors (an unknown team comes back with suggestions) and retries;
- writes the answer from the results, up to 6 rounds of tool calls.

Each skill's guidance is sent back with its first result, so it only costs tokens when that skill is used. The system prompt gives the model today's date and how far the data goes.

Twelve skills ship today: `head_to_head`, `team_record`, `team_form`, `league_table`, `record_vs_opponents`, `team_stats`, `match_search`, `referee_stats`, `league_stats`, `upcoming_fixtures`, `list_teams`, and a read-only `sql_query` fallback. To add one, copy `skills/_template`; nothing else needs editing. See [skills/README.md](skills/README.md).

Configuration:
- `OPENROUTER_API_KEY`: enables the agent. The default model is `mistralai/mistral-5-nano` on [OpenRouter](https://openrouter.ai), with `qwen/qwen3.7-flash` and `deepseek/deepseek-v4.1-flash-1214` as fallbacks (see [Choosing a model](#choosing-a-model-openrouter)). Without any key the app runs in keyword mode.
- `FOOTQA_MODEL`: use another model, e.g. `qwen/qwen3.7-flash` or `openai/gpt-5-mini`.
- `OPENAI_API_KEY` (legacy): with only an OpenAI key and no OpenRouter key, the app uses OpenAI's `gpt-5-mini` directly, as it did before. Set it in the environment, or in `config.json` under `OPENAI_API_KEY` (the older `openai_key` also works).
- `FOOTQA_LLM_BASE_URL`: use any other OpenAI-compatible server, e.g. `http://localhost:8080/v1` for llama.cpp, `http://localhost:11434/v1` for Ollama, or a vLLM server. No key needed for a local server; `FOOTQA_LLM_API_KEY` if it needs one. If the model writes its tool calls as text (`<tool_call>{...}</tool_call>`, common with small models), the agent parses those too.
- `FOOTQA_TRACE_DIR`: log every conversation, and add thumbs up/down buttons, to collect fine-tuning data. Off by default, because traces contain users' questions.

## Choosing a model (OpenRouter)
The app uses [OpenRouter](https://openrouter.ai) by default. It serves hundreds of models, OpenAI's included, behind one OpenAI-compatible API and one key, and reports the exact cost of each request. The defaults, in `core/llm.py`:
- model `mistralai/mistral-5-nano`;
- fallbacks `qwen/qwen3.7-flash`, then `deepseek/deepseek-v4.1-flash-1214`, tried in order if the main model fails or is unavailable;
- only providers that support tool calling (`require_parameters`), and none that keep or train on prompts (`data_collection: "deny"`).

`FOOTQA_MODEL` changes the model. `FOOTQA_LLM_EXTRA_BODY` (JSON) replaces the fallbacks and provider rules.

Measured in December 2026 with the same prompts and skills as the app:

| Model | Right skills | Right skills and arguments | Smoke test (10 cases) | Cost per 1000 questions | Time per question |
|---|---|---|---|---|---|
| `anthropic/claude-haiku-5.5` | 94% | 90% | 10/10 | $1.83 | 3.4 s |
| **`mistralai/mistral-5-nano`** (default) | 91% | 88% | 10/10 | **$0.20** | 3.2 s |
| `qwen/qwen3.7-flash` | 91% | 86% | 10/10 | $0.23 | 11.6 s |
| `openai/gpt-5-mini` (previous default) | 94% | 84% | 10/10 | $1.78 | 8.4 s |
| `openai/gpt-oss-120b` | 94% | 83% | 7/10 | $0.76 | 2.2 s |
| `google/gemini-3.1-flash-lite` | 91% | 81% | - | - | - |
| `deepseek/deepseek-v4.1-flash-1214` | 81% | 75% | 10/10 | $0.32 | 3.2 s |
| `qwen/qwen4-35b-a3b` | 86% | 74% | - | - | - |
| `z-ai/glm-5.3-flash` | 95% | 74% | - | - | - |
| `qwen/qwen3-30b-a3b-instruct-2507` | 98% | 64% | - | - | - |
| `openai/gpt-5-nano` | 83% | 56% | - | - | - |

"Right skills" and "Right skills and arguments" come from `scripts/eval_routing.py`: 81 held-out questions, scoring the model's first tool calls. With 81 questions, gaps of a few points are within noise. Smoke test, cost and time come from `scripts/smoke_test.py`, which runs full questions through the agent. Cost and time are averages over its 10 runnable cases (the fixtures case needs live data). Prices are OpenRouter's at the time, and models come and go, so re-run this now and then:
```
python scripts/eval_routing.py --base-url https://openrouter.ai/api/v1 --workers 8 -q \
    --model mistralai/mistral-5-nano qwen/qwen3.7-flash openai/gpt-5-mini
python scripts/smoke_test.py --base-url https://openrouter.ai/api/v1 --model mistralai/mistral-5-nano
```
The 11-model routing comparison cost about $0.35 in total. Free variants (model IDs ending in `:free`) exist, but they are limited to 20 requests a minute and 50 a day (1000 a day once you have bought $10 of credits), and their providers may log prompts. At about $0.20 per 1000 questions, a paid model is the better choice.

## Moving to a self-hosted small model
Shelved for now: a GPU server costs more than OpenRouter at this app's traffic. The tools stay, because they work with any model. The plan was to serve a small open model yourself, fine-tuned on this app's own conversations. [training/README.md](training/README.md) has the details:
1. **Measure** candidate models with `scripts/eval_routing.py`, which checks whether a model picks the right skills and arguments for synthetic questions with known correct calls, and with the smoke test (`--base-url`).
2. **Collect data:** trace real conversations (`FOOTQA_TRACE_DIR`), and distill a strong model's verified answers (`scripts/distill.py`).
3. **Fine-tune** a LoRA adapter (`training/finetune_lora.py`, needs a GPU), check it against the held-out eval, and serve it with vLLM or as a GGUF via `docker compose --profile local-llm`.

## Smoke test with the real model
The unit tests use a scripted stand-in for the model. To check the real agent end to end (does the model pick sensible skills, recover from errors, and answer from the data rather than from memory?), run:
```
python scripts/smoke_test.py                         # locally, with OPENROUTER_API_KEY set
docker compose exec app python scripts/smoke_test.py # on the server
```
It sends the questions in `scripts/smoke_cases.yaml` through the agent, then checks for each one:
- which skills were called;
- facts that must appear in the answer, all settled historical results;
- things that must not appear, to catch answers given from memory.

Each case prints PASS, FAIL (with the reason and the answer) or SKIP, along with its time and token count. The script exits with 1 if any case fails.

Useful options:
- `--only <ids>`: run only some cases.
- `--repeat 3`: run each case several times to spot flaky answers.
- `--model <name>`: compare models; with `--base-url` any OpenAI-compatible server.
- `--json report.json`: write a JSON report.

A full run makes about 25 model calls. Add a case to the YAML file whenever you add a skill.

## Run locally
```
pip install -r requirements.txt
python app.py            # http://localhost:7860
```

## Deploy to a server
Runs on any Linux machine with Docker. About 2 GB of RAM is enough, most of it for Kafka.
```
git clone <this repo> && cd Football-QA
cp .env.example .env     # add OPENROUTER_API_KEY, FOOTBALL_DATA_ORG_TOKEN, FOOTQA_AUTH
docker compose up -d --build
```
This starts five services (see `docker-compose.yml`):
- **app**: the Gradio UI on port 7860.
- **scheduler**: runs the ingestion every day at `INGEST_AT_UTC` (default 04:30) and once at startup.
- **consumer**: writes everything from Kafka into the database.
- **kafka**: the broker.
- **seed**: a one-shot service that copies the bundled database into the `footyapp-data` volume on first start.

The database uses SQLite's WAL mode, so the app keeps answering while the consumer writes.

**First start.** The bundled data ends in May 2025. On its first run, the scheduler backfills every missing season from football-data.co.uk. After that, each daily run fetches only the current season.

**Day to day:**
- Check status: `docker compose ps`
- Read logs: `docker compose logs -f scheduler consumer`
- Refresh now: `docker compose exec scheduler python -m pipeline.scheduler --once`
- Inspect Kafka: `docker compose --profile debug up -d kafka-ui`, then open http://127.0.0.1:8080
- Upgrade: `git pull && docker compose up -d --build`. The database volume is kept.

**Before exposing it publicly:**
- Set `FOOTQA_AUTH` so strangers can't spend your API credit.
- Put a reverse proxy with TLS in front of port 7860, e.g. Caddy: `reverse_proxy localhost:7860`.
- Kafka only listens on 127.0.0.1.

**Hugging Face Spaces** can host the UI on its own (`app.py` plus `requirements.txt`), but it can't run Kafka or a daily job. Data there stays at whatever database you upload.

## Rebuilding the database from the original CSVs
The repo ships with `match_db.sqlite3`, so this is only needed to rebuild it from scratch.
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

## Data ingestion: Kafka pipeline
The bundled data stops at the end of 2024-25. The `pipeline/` package keeps the DB current by streaming matches from data providers through Kafka into the same database the agent queries. On the server, `pipeline.scheduler` runs this every day; the commands below are for running it by hand.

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

The daily scheduler runs **football-data-co-uk** (results with full stats, plus the backfill) and then **football-data-org** (fixtures and the newest results). Both write to the same rows; see "Merging sources" below.

### Running it by hand
```
docker compose up -d kafka                 # just the broker, on localhost:9092
export FOOTBALL_DATA_ORG_TOKEN=...         # or put it in config.json; free at football-data.org

# terminal 1: sink (creates the topics if needed, runs until Ctrl-C)
python -m pipeline.consumer

# terminal 2: one season with full stats, then fixtures for the current season
python -m pipeline.producer --source football-data-co-uk --season 2025-2026
python -m pipeline.producer --source football-data-org
# or run the scheduler's job once, exactly as the server does
python -m pipeline.scheduler --once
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
- **Team names** (`core/teams.py`): each provider's names are mapped onto the names already in the DB ("Manchester United FC" → "Man United", "1. FC Köln" → "FC Koln"). It tries aliases first, then normalized exact matches, then a strict fuzzy match. A club it can't place, such as a newly promoted one, is stored under the source's short name and logged; add an alias for it if needed.

### Asking about upcoming games
Once `fixtures` has data, the `upcoming_fixtures` skill answers questions like:
- "When do Arsenal play next?"
- "Next match between Chelsea and Arsenal"
- "Upcoming Serie A fixtures"

Answers are as fresh as the last daily run, and the skill reports that time to the model. There is no live-score skill: with a 24-hour refresh, "live" data would be wrong most of the time. The pipeline still records live states, so a skill can be added if the refresh interval is shortened.

### Adding a source
Subclass `pipeline.sources.base.Source`: set `name` and `league_ids`, implement `fetch(league, season)` to yield `MatchRecord`s, and register the class in `pipeline/sources/__init__.py`.

### Tests
```
python -m pytest tests
```
Covers:
- parsing each source, against sample payloads in `tests/fixtures`;
- team mapping and schema validation;
- the sink's upsert and merge rules;
- every skill, checked against settled historical results;
- the agent's tool-calling loop, using a scripted stand-in for the model client;
- which model and server are used by default, and the OpenRouter options sent;
- keyword routing and the scheduler;
- the smoke-test runner, including a check that every fact its cases expect is in the data;
- the training tools: text tool-call parsing, traces and feedback, that every synthetic question's gold call runs and grades as correct, the grader, and the SFT dataset filters.
