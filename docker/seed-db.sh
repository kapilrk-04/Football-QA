#!/bin/sh
# Copy the bundled database into the data volume on first start only.
set -e
if [ -f "$FOOTQA_DB_PATH" ]; then
  echo "database already present at $FOOTQA_DB_PATH"
else
  cp /app/seed/match_db.sqlite3 "$FOOTQA_DB_PATH.tmp"
  mv "$FOOTQA_DB_PATH.tmp" "$FOOTQA_DB_PATH"
  echo "seeded $FOOTQA_DB_PATH from the bundled database"
fi
