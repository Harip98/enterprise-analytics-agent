# Enterprise Analytics Agent

Ask a business question in plain English and get an answer backed by the SQL that was run
and the documents that were read. If the evidence doesn't support the answer, it says so.

Built with **LangChain, LangGraph, FastAPI, PostgreSQL and pgvector**, over a synthetic
retail dataset of 10,000 orders and 12 policy and review documents.

## Why it's interesting

Language models write unsafe SQL and state wrong numbers with confidence. This project
treats the model as untrusted and checks its work in ordinary code:

- **SQL is checked before it runs.** A SQLGlot allowlist permits a single `SELECT` over
  known tables, and PostgreSQL enforces a read-only role behind it.
- **Figures must come from data.** Claims are matched to result cells. A number in the
  answer that isn't in the evidence downgrades it to `partial`.
- **Work is bounded.** Model calls, tool calls, rows and time all have limits, and
  rejected queries can be corrected within them.
- **Conversations are durable.** LangGraph pauses to ask about ambiguous questions and
  resumes later, even after a restart.
- **Document updates are atomic.** A new index is built alongside the old one and swapped in.

## Results

| Measurement | Result |
|---|---|
| Automated tests, including PostgreSQL and API | 106 passing, 92.8% statement coverage |
| Semantic retrieval (`nomic-embed-text`), expected document ranked first | 10 of 10 questions |
| Live holdout questions, `qwen3:4b` on a 4 GB laptop GPU | 5 of 12 met all criteria |
| Live holdout answers marked `completed` | 2, both with correct figures |

The local model did not complete either SQL-and-document holdout task. Incomplete
cases returned `partial` or `insufficient_evidence`. These checks do not establish
semantic faithfulness or production readiness. Twelve questions is a small sample;
the method and every failure are in [evaluation](docs/evaluation.md).

```mermaid
flowchart LR
    U[CLI / FastAPI] --> G[LangGraph workflow + SQLite checkpoints]
    G --> A[LangChain create_agent]
    A --> S[SQLGlot policy + read-only executor]
    A --> R[LangChain retriever]
    A --> C[Deterministic metrics]
    S --> DB[(PostgreSQL)]
    R --> V[(pgvector)]
    S --> E[Request-local evidence ledger]
    R --> E
    C --> E
    E --> F[Validated structured response]
```

## Quick start

Requires Python 3.12, uv and Docker Compose. Commands run from this repository root.

```powershell
uv sync --locked
uv run python scripts/configure_local.py
docker compose -p eaa-local up -d --wait db
uv run analytics-agent init-db
uv run analytics-agent seed --replace-synthetic-data
uv run analytics-agent ingest
```

`configure_local.py` writes random credentials to a git-ignored `.env` and never overwrites
an existing one. The database listens on localhost port 5433. `seed` replaces all business
rows, so point it only at this synthetic database.

The initial `ingest` command uses the no-cost test embedding. For actual semantic
retrieval configure your provider/model/dimensions and run `ingest --reindex`.

## Reproducible offline demos

These run the real LangChain tool loop on generated data with scripted model messages, so
they need no credentials and call no model.

```powershell
uv run analytics-agent ask --mode agent --question "What is annual net revenue?" --fixture-script demos/sql.json
uv run analytics-agent ask --mode agent --question "How is net revenue defined?" --fixture-script demos/rag.json
uv run analytics-agent ask --mode workflow --question "Investigate West net revenue decline in Q4 versus Q3" --fixture-script demos/hybrid.json
```

The scripts fix the tool calls in advance. They demonstrate the pipeline, not reasoning.

## Use a real model

Set these values in `.env` deliberately; no inference runs unless enabled.

```dotenv
EAA_ENABLE_INFERENCE=true
EAA_PROVIDER=ollama
EAA_MODEL=qwen3:4b
EAA_OLLAMA_URL=http://localhost:11434
EAA_OLLAMA_REASONING=true
EAA_OLLAMA_CONTEXT_TOKENS=8192
EAA_MAX_OUTPUT_TOKENS=4000
EAA_MODEL_TIMEOUT=240
EAA_REQUEST_TIMEOUT=480
EAA_EMBEDDING_PROVIDER=ollama
EAA_EMBEDDING_MODEL=nomic-embed-text
EAA_EMBEDDING_DIMENSIONS=768
```

Install Ollama separately and pull the models you choose. The chat model must support tool
calling. Thinking models need a larger output and context budget; see the
[provider guide](docs/providers.md) for tested settings. For hosted OpenAI or Gemini, set
`EAA_PROVIDER`, `EAA_MODEL`, `EAA_MODEL_API_KEY` and the matching embedding settings.
Hosted calls may cost money.

```powershell
uv run analytics-agent ingest --reindex
uv run analytics-agent ask --mode sql --question "What was net revenue in 2024?"
uv run analytics-agent ask --mode rag --question "How are refunds recognized?"
uv run analytics-agent ask --mode agent --question "Compare regional net revenue against targets"
uv run analytics-agent ask --mode workflow --question "Compare performance"
# Use the returned session ID when resuming a paused clarification:
uv run analytics-agent ask --mode workflow --session YOUR_SESSION --resume --question "Net revenue for West in Q4 2024"
```

## API

```powershell
uv run uvicorn analytics_agent.api:create_app --factory --host 127.0.0.1 --port 8000
```

Interactive API docs are at `http://127.0.0.1:8000/docs`. Send `X-API-Key` with
chat requests. A new chat returns `session_id` and a one-time `session_token`;
subsequent access requires that token in `X-Session-Token`. Treat it as a secret.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Process liveness |
| `GET /ready` | Business DB, index configuration and checkpoint availability |
| `POST /v1/chat` | `{ "question": "...", "session_id": null }` |
| `POST /v1/chat/resume` | `{ "session_id": "...", "clarification": "..." }` |
| `GET /v1/sessions/{id}` | Authorized status and evidence summary |
| `POST /v1/documents/ingest` | `{ "reindex": false }`; use the distinct admin key |

Readiness does not make a paid model call or certify live model availability.
The ingestion endpoint indexes the configured local corpus only. It accepts no
filesystem paths, remote URLs or file uploads.

To run the container API after database initialization and ingestion:

```powershell
docker compose -p eaa-local --profile app up -d --build
```

For container-to-host Ollama, Compose uses `EAA_CONTAINER_OLLAMA_URL=http://host.docker.internal:11434`; keep `EAA_OLLAMA_URL=http://localhost:11434` for the host CLI.
Checkpoints and session capabilities persist in the `app_state` volume. This is a
single-process local deployment; use one Uvicorn worker. See [operations](docs/operations.md).

## Tests and evaluation

```powershell
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -q
# Dedicated PostgreSQL + pgvector + offline/API tests, with coverage:
uv run python scripts/check.py
# Reproducible fixture comparisons, including JSON/JSONL/Markdown exports:
uv run analytics-agent evaluate --mode components --postgres --output data/generated/components
uv run analytics-agent evaluate --mode agent --postgres --output data/generated/agent
uv run analytics-agent evaluate --mode workflow --postgres --output data/generated/workflow
```

Plain `pytest` skips the database tests. `scripts/check.py` runs everything, using the
database in `.env`, and replaces its synthetic rows. Live evaluation needs inference
enabled plus `evaluate --live --postgres`; add `--split holdout` or `--case EAA-001` to
run a subset. See [evaluation](docs/evaluation.md) for method and limits.

## Business semantics and limits

10,000 deterministic 2024 orders; four regions; six products; three customer segments;
returns; 48 region/month targets; 12 synthetic documents. All money is USD. Net
revenue subtracts total line discounts and proportional refunds, recognized in the
original order period. Reference date is **2025-01-01**. Designed seasonality and
West's Q4 drop describe simulation inputs, not real-world causal explanations.

These checks trace figures to evidence; they do not prove that the wording is right or that
a cause is real. External tracing is off unless enabled. The model has no shell, Python,
database-write or network tool. See the [security model](docs/security.md).

## More

[Architecture](docs/architecture.md) · [Security](docs/security.md) ·
[Evaluation](docs/evaluation.md) · [Operations](docs/operations.md) ·
[Providers](docs/providers.md) · [Design decisions](docs/decisions) ·
[Contributing](CONTRIBUTING.md)

## License

[MIT](LICENSE)
