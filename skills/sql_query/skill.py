import re
import sqlite3
import time

from core.skills import SkillError

PARAMETERS = {
    "type": "object",
    "properties": {"sql": {"type": "string", "description": "A single SELECT (or WITH ... SELECT) statement."}},
    "required": ["sql"],
}

MAX_ROWS = 200
TIME_LIMIT_S = 3.0


def run(ctx, sql):
    statement = sql.strip().rstrip(";").strip()
    if not re.match(r"(?is)^(select|with)\b", statement):
        raise SkillError("only SELECT queries are allowed")
    conn = ctx.connect()
    try:
        conn.execute("PRAGMA query_only = ON")  # the connection cannot write
        deadline = time.monotonic() + TIME_LIMIT_S
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10000)
        try:
            cur = conn.execute(statement)
            rows = cur.fetchmany(MAX_ROWS + 1)
        except sqlite3.OperationalError as exc:
            if "interrupted" in str(exc):
                raise SkillError(f"query took longer than {TIME_LIMIT_S:.0f}s; narrow it down") from None
            raise SkillError(f"SQL error: {exc}") from None
        except sqlite3.Error as exc:
            raise SkillError(f"SQL error: {exc}") from None
    finally:
        conn.close()
    return {
        "columns": [d[0] for d in cur.description or []],
        "rows": [list(r) for r in rows[:MAX_ROWS]],
        "truncated": len(rows) > MAX_ROWS,
    }
