# Local validation

Validation date: 2026-12-28. Python 3.12.15. Synthetic dataset `retail-2024-v1`, seed 42.

## Automated checks

| Check | Measured result |
|---|---|
| Full suite, including PostgreSQL/pgvector integration | **106 passed**, one dependency warning |
| Statement coverage | **92.8%**: 1,366 / 1,472 statements |
| Full-suite duration | 153.50 seconds |
| Ruff lint and format | Passed |
| Strict mypy over application modules | Passed |
| Docker image build | Passed; non-root runtime |
| Versioned fixture evaluations | 30 component cases; 60 agent cases; 60 workflow cases |

The coverage receipt is from the complete 106-test run, not the older coverage file in
the repository root. The warning concerns the deprecated `langchain-community` package,
retained for the current SQLDatabase/loader integration.

The checks cover SQL policy and read-only permissions, query caps/timeouts, schema
constraints, idempotent seeding, vector-index updates, metadata filters, citation and
numeric checks, API authentication, blank admin-key handling, session isolation and
expiry, durable clarification/resume, malformed responses, and execution limits.

## Live checks

Live inference uses local Ollama models and PostgreSQL/pgvector. The completed run covers a
12-case labeled holdout subset of the 60-case corpus, with **5/12 tasks passing (41.7%)**
and reference SQL matches in **3/7** applicable cases. A full 60-case live run was not
performed. The separate semantic check ranked the expected source first on **10/10**
document queries. See [evaluation](evaluation.md) for failures and denominators,
and [providers](providers.md) for the exact local model limits.

The retrieval-only semantic check and the end-to-end model check measure different
things. A document can be retrieved correctly while the agent still fails to answer
with valid evidence. Fixture SQL checks are reference-query parity tests, not text-to-SQL
accuracy. No hosted provider, semantic judge or hosted CI result is claimed.

## Reproduce

```powershell
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -q
uv run python scripts/check.py
```

`scripts/check.py` replaces business rows in its configured database. Use a dedicated
synthetic test instance. Some integration checks also replace the active vector index;
keep test infrastructure separate from an in-progress live evaluation. Plain pytest
skips database checks unless explicitly enabled.

## Limits

- Numeric and citation checks do not prove prose faithfulness, causal explanations or
  the business meaning of a real figure. The security guide describes the remaining gaps.
- SQLite persistence and resource controls are for one process/worker. Inactive vector
  snapshots need maintenance; this is not a distributed identity/session architecture.
- A synchronous dependency may finish after an HTTP timeout, with its worker slot still
  reserved. Threads are not forcibly killed.
- Image tags are development tags. No public deployment, hosted CI run or optional
  frontend is included in this local verification.

Credentials, generated state, coverage data and internal working notes are excluded
from Git. The release keeps one local commit and has no remote.
