# rag-starter

[![CI](https://github.com/numankhan4/rag-starter/actions/workflows/ci.yml/badge.svg)](https://github.com/numankhan4/rag-starter/actions/workflows/ci.yml)
![license](https://img.shields.io/badge/license-MIT-38bdf8)
![stack](https://img.shields.io/badge/stack-FastAPI%20%2B%20Next.js-0ea5e9)

A small, readable **retrieval-augmented generation (RAG)** starter: ingest documents, retrieve the most relevant
chunks, and answer questions **with citations** — FastAPI backend, Next.js frontend.

It runs fully offline out of the box (deterministic hashing embeddings + extractive answers), so you can read,
test and extend every step before plugging in real models like Claude or a vector database.

## How it works

```mermaid
flowchart LR
  A[Document] --> B[Chunk<br/>overlapping windows]
  B --> C[Embed]
  C --> D[(Vector store)]
  Q[Question] --> E[Embed] --> F[Top-k search]
  D --> F --> G[Answer with<br/>numbered citations]
```

| Step | Default (offline) | Pluggable via |
| --- | --- | --- |
| Chunking | word windows with overlap (or heading-aware recursive via `CHUNKER=recursive`) | `app/chunking.py` |
| Embeddings | `HashingEmbedder` (feature hashing, L2-normalised) | `Embedder` protocol |
| Vector store | `InMemoryVectorStore` (cosine similarity) | store interface |
| Answering | `ExtractiveAnswerer` (best sentences + `[n]` citations) | `Answerer` protocol |

## Quick start

```bash
# Docker
docker compose up --build        # web: http://localhost:3000  api: http://localhost:8000/docs

# or locally (Python 3.10+, Node 22+)
bash scripts/setup-dev.sh
(cd backend && uvicorn app.main:app --reload)
(cd frontend && npm run dev)
```

## API

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| `POST` | `/ingest` | `{ doc_id, text, title? }` | `{ doc_id, chunks }` — re-ingesting replaces the document |
| `POST` | `/ingest/file` | multipart: `file` (`.md`, `.html`, `.txt`, `.pdf` — PDF needs the optional `pypdf` package, otherwise 415), optional `doc_id` (default: filename), `title` | `{ doc_id, chunks }` — markup stripped, script/style removed, title from `<title>`/first heading |
| `POST` | `/query` | `{ question, k?, mode?, doc_ids?, title_contains? }` | `{ answer, citations, sources[] }` — each source has `start`/`end` character offsets into the ingested text and the nearest preceding Markdown `heading` (or `null`). `mode`: `vector` (default), `keyword` (BM25) or `hybrid` (reciprocal rank fusion). Optional `doc_ids` restricts retrieval to those documents; `title_contains` keeps only documents whose title contains the substring (case-insensitive); both combine with AND, applied before ranking |
| `DELETE` | `/documents/{doc_id}` | — | `{ removed_chunks }` |
| `GET` | `/health` | — | `{ status, chunks, documents }` |

Errors (404, 422, 500) always use one shape, documented in OpenAPI at `/docs`:
`{ "error": { "code": "not_found" | "validation_error" | "internal_error", "message": "..." } }`.

Every response carries an `X-Request-ID` header: a valid incoming value (letters, digits, `._-`, up to 128 chars)
is echoed back, otherwise one is generated. Logs are emitted as JSON lines (one per request, including
`request_id`, `method`, `path`, `status`, `duration_ms`).

## Configuration

The backend reads these optional environment variables (see `backend/app/settings.py`); invalid values fail at startup.

| Variable | Default | Meaning |
| --- | --- | --- |
| `CORS_ORIGINS` | `http://localhost:3000` | Comma-separated allowed origins |
| `CHUNKER` | `words` | `words` (fixed word windows) or `recursive` (headings, then paragraphs, sentences, words) |
| `CHUNK_SIZE` | `120` | Max words per chunk |
| `CHUNK_OVERLAP` | `20` | Words shared between chunks (< `CHUNK_SIZE`) |
| `TOP_K` | `4` | Default number of sources when `/query` omits `k` (1–20) |
| `EMBEDDER` | `hashing` (or `voyage` if `VOYAGE_API_KEY` is set) | `hashing` (offline) or `voyage` (Voyage AI) |
| `VOYAGE_API_KEY` | _unset_ | Enables the Voyage AI embedder (`VoyageEmbedder`); never needed for tests or offline use |
| `VOYAGE_MODEL` | `voyage-3.5` | Voyage embedding model |
| `ANSWERER` | `extractive` | Answer provider (only `extractive`, offline, for now) |

## Development

```bash
bash scripts/check.sh   # ruff + pytest + typecheck + tests + production build
```

See [ROADMAP.md](ROADMAP.md) for what's next.

## How this repo is built

Like [wp-headless-kit](https://github.com/numankhan4/wp-headless-kit), this project doubles as a demo of an
AI-assisted engineering workflow I designed: a daily GitHub Action picks the next roadmap issue, Claude implements
it with tests and opens a PR, an AI review comments on it, CI must pass, and code changes are reviewed and merged
by me. Commits carry a `Co-authored-by: Claude` trailer. The workflows are in [`.github/workflows`](.github/workflows).

## License

MIT © Numan Ul Haq
