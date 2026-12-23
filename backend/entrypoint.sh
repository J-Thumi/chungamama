#!/bin/sh
set -e

echo "[backend] waiting for the database..."
python - <<'PY'
import sys, time
from sqlalchemy import text
from app.db.session import engine

for attempt in range(60):
    try:
        with engine.connect() as c:
            c.execute(text("select 1"))
        print("[backend] database is reachable")
        break
    except Exception as e:
        print(f"[backend] database not ready ({type(e).__name__}), retry {attempt + 1}/60")
        time.sleep(2)
else:
    sys.exit("[backend] database never became reachable")
PY

echo "[backend] creating missing tables"
python create_tables.py

echo "[backend] starting API"
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips='*'
