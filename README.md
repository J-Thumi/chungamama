# Chungamama

**Kitabu chako cha afya, sasa kinazungumza nawe** — "your health book, now
talking to you."

Chungamama is a Swahili/English maternal and child health assistant built on
WHO and Kenya Ministry of Health guidance, including the MOH mother-and-child
health booklet (MOH216). A mother can chat (text or voice) in Swahili or
English, get answers grounded in the booklet and curated guidance, follow
week-by-week pregnancy content and guides, and — when the assistant detects
danger signs — be escalated to a clinician who reviews the case in a
dashboard.

> ⚠️ **Read [Security](#security--read-before-deploying) before deploying.**
> This codebase has known critical auth issues that must be fixed before any
> real patient data touches it.

## Architecture

```
                        ┌────────────────────────────────────────────┐
  Browser ──HTTPS──►    │  nginx / CapRover proxy                    │
                        │    /       ─► frontend (Next.js, :3000)    │
                        │    /api/   ─► backend  (FastAPI, :8000)    │
                        └──────────────────┬─────────────────────────┘
                                           │  POST /chat /transcribe /speak
                                           ▼
                                   rag service (FastAPI, :9000, internal)
                                     │            │              │
                          retrieval  │   generate │   translate/ │
                                     ▼            ▼   speech     ▼
                              Postgres+pgvector  Ollama     HF models
                              (users, patients,  (llama3.2) (bge-m3 embeddings,
                               escalations,                 NLLB MT, ASR, TTS)
                               moh216_chunks)
```

| Service    | Stack                                   | Port | Exposure |
|------------|-----------------------------------------|------|----------|
| `frontend` | Next.js 14.2.5, React 18                | 3000 | Public (via proxy) |
| `backend`  | FastAPI, SQLAlchemy, JWT auth           | 8000 | Public (via proxy `/api/`) |
| `rag`      | FastAPI, LangChain PGVector, Ollama     | 9000 | **Internal only** |
| `ollama`   | Ollama serving `llama3.2`               | 11434 | **Internal only** |
| `db`       | Postgres 14 + pgvector                  | 5432 | **Internal only** |
| `proxy`    | nginx (compose only)                    | 8080 | Local entry point |

The backend is the only public API. It owns users/patients/escalations and
proxies assistant calls to the RAG service, which does retrieval over the
`moh216_chunks` pgvector table, rule-based intent/risk classification,
generation via Ollama, Swahili↔English translation (NLLB-200), speech-to-text
and text-to-speech. The RAG endpoints are unauthenticated by design and must
never be published directly.

## Repository layout

```
frontend/   Next.js app — see frontend/README.md (source currently missing!)
backend/    FastAPI API: app/{core,db,models,routers,schemas,services},
            create_tables.py, entrypoint.sh, Dockerfile
rag/        Assistant service: service.py (HTTP), rag_core.py (retrieval/
            classification/generation), mt.py, asr.py, tts.py,
            ingest*.py + *_chunks.json (knowledge base), query.py (CLI)
db/         Postgres init (pgvector extension)
nginx/      Same-origin proxy config used by docker-compose
docker-compose.yml
.env.example
```

## Prerequisites

- Docker with Compose v2
- ~15 GB free disk (Ollama model ~2 GB, embedding/MT models several GB,
  RAG image with CPU torch)
- CPU-only works but is slow (see [Known limitations](#known-limitations));
  a GPU makes chat and embeddings far faster
- A prebuilt frontend `.next` directory in `frontend/` — the frontend
  source is not in this repo yet, see [frontend/README.md](frontend/README.md)

## Quickstart

```bash
cp .env.example .env
# Edit .env: set POSTGRES_PASSWORD, SECRET_KEY (openssl rand -hex 32),
# and make the passwords inside DATABASE_URL / RAG_DATABASE_URL match.

docker compose up -d db ollama
docker compose exec ollama ollama pull llama3.2

docker compose up -d --build

# Seed the knowledge base (first run downloads the bge-m3 embedding
# model, ~2 GB, into the hf-cache volume):
docker compose exec rag python ingest.py          # MOH216 curated chunks
docker compose exec rag python ingest_own.py      # additional EN/SW chunks
```

Then open <http://localhost:8080>. The backend API docs are at
<http://localhost:8000/docs> and health checks at `:8000/health`
(backend) and inside the compose network at `rag:9000/health`.

Verify the assistant end to end:

```bash
curl -s localhost:8080/api/v1/assistant/chat \
  -H 'Content-Type: application/json' \
  -d '{"message": "Habari, nina ujauzito wa wiki 20"}'
```

Expect a grounded Swahili reply. On CPU a real question takes 1–2 minutes;
greetings/smalltalk return instantly.

### First clinician account

Register through the API (roles: `mother`, `chw`, `clinician`):

```bash
curl -s localhost:8000/api/v1/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"full_name": "Your Name", "email": "you@example.com",
       "password": "choose-a-strong-password", "role": "clinician"}'

curl -s localhost:8000/api/v1/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"email": "you@example.com", "password": "choose-a-strong-password"}'
# → {"access_token": "...", "token_type": "bearer"}  (valid 24h)
```

Clinicians can then read `GET /api/v1/escalations` with
`Authorization: Bearer <token>`. Note the security warning below:
clinician self-registration is currently open to anyone.

## Environment variables

All variables live in `.env` (see `.env.example` for placeholders).
Never commit a real `.env`.

| Variable | Used by | Purpose |
|----------|---------|---------|
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | db | Database credentials |
| `DATABASE_URL` | backend | SQLAlchemy URL, `postgresql://…@db:5432/…` |
| `RAG_DATABASE_URL` | rag | Same DB, psycopg3 form `postgresql+psycopg://…` (required by langchain-postgres) |
| `SECRET_KEY` | backend | JWT signing key — long random string |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | backend | JWT lifetime (default 1440) |
| `ASSISTANT_SERVICE_URL` | backend | RAG chat endpoint, `http://rag:9000/chat` |
| `CORS_ORIGINS` | backend | JSON list of allowed browser origins |
| `OLLAMA_HOST` | rag | Ollama base URL, `http://ollama:11434` |
| `OLLAMA_MODEL` | rag | Generation model (default in code `llama3.1`; use `llama3.2` on CPU) |
| `OLLAMA_NUM_PREDICT` | rag | Max generated tokens (220 in production) |
| `HF_HOME` | rag | Hugging Face cache dir (`/models/hf` volume) |
| `HF_TOKEN` | rag | Only for gated HF models (e.g. Sunbird ASR) |
| `ASR_MODEL` / `ASR_DEVICE` | rag | Speech-to-text model/device |
| `EMBEDDING_DEVICE` / `MT_DEVICE` / `MT_MODEL` | rag | Embedding & translation model placement |
| `TTS_ENGINE` | rag | Text-to-speech engine override |
| `NEXT_PUBLIC_API_URL` | frontend | Assistant chat path (`/api/v1/assistant/chat`) |

## Knowledge base / ingestion

The RAG service answers from the `moh216_chunks` table (1024-dim `bge-m3`
embeddings). Seed/refresh it with:

```bash
docker compose exec rag python ingest.py        # moh216_chunks.json (curated, intent-tagged)
docker compose exec rag python ingest_own.py    # own_chunks.json + own_chunks_sw.json
docker compose exec rag python ingest_pdf.py file.pdf "Source name" --priority high
docker compose exec rag python query.py "Nina maumivu makali ya kichwa, nifanye nini?"
```

`ingest.py --reset` drops the whole table (including PDF chunks) — needed
after changing the embedding model, since `EMBEDDING_MODEL` and
`VECTOR_SIZE` in `rag/rag_core.py` must always match the stored vectors.
See [rag/README.md](rag/README.md) for design details.

## Security — read before deploying

A security audit (2026-12-22) found issues that are **not yet fixed** in
this code. Do not put real patient data on a deployment until at least the
critical items are addressed:

- **Critical:** `/api/v1/patients` can be read and created **without
  authentication**, and there are no ownership checks (IDOR) — any caller
  can read any patient record by ID.
- **Critical:** anyone can **self-register as a clinician** (or CHW);
  role selection at registration is open for the pilot and must be gated
  (invite/staff provisioning) before real deployment.
- **High:** no login rate limiting or password policy; password-reset
  tokens are written to backend logs and no email/SMS delivery is wired up.
- **Medium:** unauthenticated assistant chat/transcribe/speak with no
  size/rate limits (each chat holds CPU ~2 minutes); public API docs
  (`/docs`, `/openapi.json`); missing security headers; 24h JWTs in
  `localStorage` with no revocation; account-enumeration signals.

Operational rules that follow from the design:

- Keep `rag`, `ollama` and `db` on a private network only.
- Set a real `SECRET_KEY` and database password via `.env`; the defaults
  in code/`.env.example` are placeholders.
- Terminate HTTPS at the proxy and force redirects.

## Known limitations

- **Speech-to-text uses open Whisper:** since 2026-12-25 `asr.py` defaults
  to `openai/whisper-small` (the intended `chungamama_asr_merged` checkpoint
  was never on the server and Sunbird/SunflowerASR is gated). It hears
  Swahili well enough for the check-and-correct input box but a fine-tuned
  model would do better; set `ASR_MODEL` to swap one in (SunflowerASR also
  needs terms accepted + `HF_TOKEN`). ASR and Swahili TTS warm up at RAG
  startup so the first voice tap is not a ~1-minute cold load.
- **CPU latency:** on a CPU-only server with `llama3.2`, a real chat answer
  takes ~1–2 minutes (English faster than Swahili). `llama3.1` (8B) is too
  slow without a GPU. The backend chat timeout is 300s; keep proxy
  timeouts ≥300s too.
- **Frontend source missing:** only build output was recovered from the
  deployed image — see [frontend/README.md](frontend/README.md).
- **Session memory is in-process** in the RAG service (per `session_id`
  dict); it does not survive restarts or scale across replicas.
- Footer contact details in the current frontend build are placeholders.

## Production notes

Production runs on CapRover (Docker Swarm) behind nginx with Let's Encrypt:

- `chungamamafrontend.jostech.co.ke` → frontend `:3000`, with `/api/`
  proxied to the backend (300s timeouts, 50 MB body limit) and
  `/images/` rewritten to `/Images/` (casing mismatch in the build).
- `chungamamabackend.jostech.co.ke` → backend `:8000`.
- RAG, Ollama and Postgres are internal-only (no published ports).
- `OLLAMA_KEEP_ALIVE=24h` keeps the model loaded; the RAG service warms up
  translation + Ollama at startup; the HF cache lives on a persistent
  volume so restarts don't re-download models.
- The December 2026 runtime patches (RAG warm-up, connection-pool
  pre-ping, Ollama env-driven model/`num_predict`, backend 300s chat
  timeout, ASR syntax fix, brand name "Home" → "Chungamama") are baked
  into the source in this repo — except the brand rename, which is a
  bind-mounted build-output patch (titles, navbar, footer, copyright,
  copy; see `frontend/README.md`) until frontend source is restored.

## License

Not yet specified — all rights reserved by the project owner until a
license is added.
