import csv
import os
import re
import sqlite3
from datetime import datetime
from typing import Optional, Sequence

import pandas as pd

from .config import DATA_DIR, DB_PATH, TABLE_NAME


def _sanitize_col(name: str) -> str:
    name = str(name).strip()
    name = re.sub(r"[^0-9a-zA-Z_]", "_", name)
    if not name or name[0].isdigit():
        name = "col_" + name
    return name


def _pandas_series_to_sql_type(series: pd.Series) -> str:
    s = series.dropna()
    if s.empty:
        return "TEXT"
    if pd.api.types.is_integer_dtype(s):
        return "INTEGER"
    if pd.api.types.is_float_dtype(s):
        return "REAL"
    try:
        as_int = s.astype("Int64")
        if as_int.notna().all():
            return "INTEGER"
    except Exception:
        pass
    return "TEXT"


def _date_convert(date_str: str) -> Optional[str]:
    if not date_str or pd.isna(date_str):
        return None

    date_str = str(date_str).strip()
    formats = (
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%d/%m/%y",
        "%d-%m-%Y",
        "%d-%m-%y",
        "%m/%d/%Y",
        "%m/%d/%y",
        "%d.%m.%Y",
        "%d.%m.%y",
    )
    for fmt in formats:
        try:
            dt = datetime.strptime(date_str, fmt)
            if dt.year < 100:
                dt = dt.replace(year=dt.year + 2000)
            return dt.date().isoformat()
        except ValueError:
            continue

    try:
        return pd.to_datetime(date_str, errors="raise").date().isoformat()
    except Exception:
        return date_str


def create_table_from_csv(db_name: str, table_name: str, csv_file: str, sample_rows: int = 1000) -> None:
    df = pd.read_csv(csv_file, nrows=sample_rows)
    col_defs = []
    col_names = []
    for col in df.columns:
        col_s = _sanitize_col(col)
        col_names.append(col_s)
        sql_type = _pandas_series_to_sql_type(df[col])
        col_defs.append(f'"{col_s}" {sql_type}')
    col_defs.append('"league_name" TEXT')
    col_names.append("league_name")
    cols_sql = ", ".join(col_defs)
    create_sql = f'CREATE TABLE IF NOT EXISTS "{table_name}" (id INTEGER PRIMARY KEY AUTOINCREMENT, {cols_sql})'
    conn = sqlite3.connect(db_name)
    cur = conn.cursor()
    cur.execute(create_sql)
    conn.commit()
    conn.close()


def load_csv_to_sqlite(
    db_name: str,
    table_name: str,
    csv_file: str,
    batch_size: int = 500,
    league_name: Optional[str] = None,
) -> int:
    conn = sqlite3.connect(db_name)
    cur = conn.cursor()
    league_name = league_name or os.path.basename(csv_file).split("/")[0]

    with open(csv_file, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        raw_cols = [_sanitize_col(c) for c in header]
        col_names = raw_cols + ["league_name"]
        placeholders = ",".join(["?"] * len(col_names))
        cols = ", ".join(f'"{c}"' for c in col_names)
        insert_sql = f'INSERT INTO "{table_name}" ({cols}) VALUES ({placeholders})'

        batch = []
        inserted = 0

        for row in reader:
            if len(row) < len(raw_cols):
                row = row + [""] * (len(raw_cols) - len(row))
            elif len(row) > len(raw_cols):
                row = row[: len(raw_cols)]

            for i, col_name in enumerate(raw_cols):
                if "date" in col_name.lower():
                    row[i] = _date_convert(row[i])

            row_with_league = tuple(row) + (league_name,)
            batch.append(row_with_league)

            if len(batch) >= batch_size:
                cur.executemany(insert_sql, batch)
                conn.commit()
                inserted += len(batch)
                batch = []

        if batch:
            cur.executemany(insert_sql, batch)
            conn.commit()
            inserted += len(batch)

    conn.close()
    return inserted


def ingest_league_csvs(
    data_dir: str = DATA_DIR,
    leagues: Sequence[str] = ("premier-league", "la-liga", "serie-a", "bundesliga", "ligue-1"),
    db_path: str = DB_PATH,
    table_name: str = TABLE_NAME,
) -> None:
    for league in leagues:
        tdir = os.path.join(data_dir, league)
        if not os.path.isdir(tdir):
            continue
        for filename in os.listdir(tdir):
            if not filename.endswith(".csv"):
                continue
            csv_path = os.path.join(tdir, filename)
            create_table_from_csv(db_path, table_name, csv_path)
            load_csv_to_sqlite(db_path, table_name, csv_path, league_name=league)
