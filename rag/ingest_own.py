"""
Loads own_chunks.json into the same vector table as ingest.py (moh216_chunks).

Safety gate: only chunks whose review_status is "reviewed" are loaded. A chunk
stays "DRAFT - not clinically reviewed" until a midwife or clinician has signed
it off and someone sets review_status to "reviewed" (and fills reviewer and
reviewed_on) in own_chunks.json. Use --include-draft ONLY on your own computer
to test retrieval; never on anything real users can reach.

The Swahili file is loaded too: a Swahili question then finds Swahili text directly.
Usage (from rag_starter, with the same .env as ingest.py):
    python ingest_own.py                  # reviewed chunks only
    python ingest_own.py --include-draft  # testing only

Running it twice adds each chunk twice. If you re-run, clear the table first.
"""
import argparse
import asyncio
import json
import os
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGEngine, PGVectorStore

load_dotenv()

DATABASE_URL = os.environ["DATABASE_URL"]
# Must be the SAME model and size the assistant searches with (rag_core.py),
# or retrieval silently returns garbage. Imported, not copied, so they cannot drift.
from rag_core import TABLE_NAME, EMBEDDING_MODEL, VECTOR_SIZE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", action="append",
                    help="chunk file (repeat for several). Default: own_chunks.json and own_chunks_sw.json")
    ap.add_argument("--include-draft", action="store_true")
    args = ap.parse_args()

    chunks = []
    for path in (args.file or ["own_chunks.json", "own_chunks_sw.json"]):
        with open(path, encoding="utf-8") as f:
            chunks += json.load(f)

    keep = [c for c in chunks if args.include_draft or c.get("review_status") == "reviewed"]
    skipped = len(chunks) - len(keep)
    print(f"{len(chunks)} chunks in file, {len(keep)} to load, {skipped} skipped as not reviewed.")
    if not keep:
        print("Nothing to load. Chunks need review_status = 'reviewed'.")
        return

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={"device": os.getenv("EMBEDDING_DEVICE", "cpu")})
    engine = PGEngine.from_connection_string(url=DATABASE_URL)
    # The table normally exists already (ingest.py made it, with your MOH216 chunks).
    # Create it only if missing. NEVER pass overwrite_existing=True here: that
    # would delete the MOH216 content.
    try:
        engine.init_vectorstore_table(table_name=TABLE_NAME, vector_size=VECTOR_SIZE)
    except Exception as e:
        if "already exists" not in str(e):
            raise
        print(f"Table '{TABLE_NAME}' already exists: adding to it.")
    store = PGVectorStore.create_sync(engine=engine, table_name=TABLE_NAME, embedding_service=embeddings)

    docs = [
        Document(
            page_content=c["text"],
            metadata={
                "id": c["id"],
                "topic": c["topic"],
                "intent": c["intent"],
                "heading": c["heading"],
                "source": c["source"],
                # urgency: "routine" or "urgent". It describes the section's own advice;
                # it must NOT be used to decide whether to show the emergency message.
                "urgency": c["urgency"],
                "review_status": c["review_status"],
                "language": c.get("language", "en"),
                "english_id": c.get("english_id", c["id"]),
            },
        )
        for c in keep
    ]
    store.add_documents(docs)
    print(f"Stored {len(docs)} chunks in '{TABLE_NAME}'.")


if __name__ == "__main__":
    main()
