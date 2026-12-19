import os

DATA_DIR = "../data/football-datasets/datasets"
DB_PATH = os.getenv("FOOTQA_DB_PATH", "match_db.sqlite3")
TABLE_NAME = "matches"
FIXTURES_TABLE = "fixtures"
DEFAULT_LEAGUE = "premier-league"
