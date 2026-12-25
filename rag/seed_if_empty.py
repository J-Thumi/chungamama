"""
One-shot knowledge-base seed for docker-compose (the `seed` service).

Runs on every `docker compose up`, but only does work once:
  - ensures the pgvector extension exists (db/init.sql only runs on a
    brand-new Postgres volume; this covers pre-existing volumes too),
  - if the moh216_chunks table already has rows, exits immediately,
  - otherwise runs ingest.py, which embeds moh216_chunks.json with
    bge-m3 (downloads ~2 GB into HF_HOME on first run) and stores the
    vectors. ingest.py is idempotent (stable IDs), so re-running it
    manually later is safe.

Deliberately does NOT load own_chunks*.json: those chunks are gated on
clinical review (see ingest_own.py) and must be loaded explicitly.
"""
import os
import subprocess
import sys
import time

import psycopg

# DATABASE_URL arrives in psycopg3 form (postgresql+psycopg://...);
# psycopg itself wants the plain postgresql:// form.
DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql+psycopg://chungamama:chungamama@db:5432/chungamama"
).replace("postgresql+psycopg://", "postgresql://", 1)

TABLE_NAME = "moh216_chunks"


def chunk_count() -> int:
    """Rows in the chunks table, or 0 if the table doesn't exist yet."""
    for attempt in range(30):
        try:
            with psycopg.connect(DATABASE_URL, connect_timeout=5) as conn:
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                conn.commit()
                exists = conn.execute(
                    "SELECT to_regclass(%s)", (TABLE_NAME,)
                ).fetchone()[0]
                if exists is None:
                    return 0
                return conn.execute(
                    f"SELECT count(*) FROM {TABLE_NAME}"
                ).fetchone()[0]
        except psycopg.OperationalError as e:
            print(f"[seed] database not ready ({e.__class__.__name__}), "
                  f"retry {attempt + 1}/30", flush=True)
            time.sleep(2)
    sys.exit("[seed] database never became reachable")


def main() -> None:
    count = chunk_count()
    if count > 0:
        print(f"[seed] {TABLE_NAME} already has {count} chunks — nothing to do.")
        return
    print("[seed] knowledge base is empty — running ingest.py "
          "(first run downloads the bge-m3 embedding model, ~2 GB)...",
          flush=True)
    result = subprocess.run([sys.executable, "ingest.py"], check=False)
    if result.returncode != 0:
        sys.exit(f"[seed] ingest.py failed with exit code {result.returncode}")
    print(f"[seed] done — {chunk_count()} chunks in {TABLE_NAME}.")


if __name__ == "__main__":
    main()
