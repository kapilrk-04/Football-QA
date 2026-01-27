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
