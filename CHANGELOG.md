# Changelog

## 1.1.0

- Record the local Qwen3 4B holdout result (5/12 tasks) and separate semantic retrieval measurements.
- Validate reviewed boundaries with 106 tests and 92.8% statement coverage.
- Honor the full middleware/model-call budget and document thinking/output limits.

- Fix: a blank admin key disables ingestion instead of matching an empty header.
- Fix: reject constant-only SQL figures; flag prose figures absent from the evidence.
- Fix: expire idle sessions, and return session credentials when a first turn times out.
- Fix: readiness no longer competes with chat requests for capacity.
- Fix: a model-requested clarification no longer uses up the evidence retry.
- Fix: colons in SQL string literals; case folding of unquoted SQL identifiers.
- Let the model correct rejected queries, and support window functions and `TO_CHAR`.
- Recover a structured answer when a model stops in plain text; name truncated output.
- Score evaluation SQL by values rather than aliases; stop counting outages as safe.
- Add `evaluate --split` and `--case`.

## 1.0.0

- Add standalone LangChain SQL and document chains with structured contracts.
- Enforce SQL AST/scope policy, read-only permissions, bounded results and repair.
- Add pgvector snapshots, stable provenance, corpus updates and metadata filters.
- Add create_agent tools, deterministic calculations and execution budgets.
- Add durable LangGraph conversations, clarification/resume and evidence validation.
- Add authenticated FastAPI endpoints and persistent session capability checks.
- Add the 60-case evaluation corpus, explicit fixture baselines and exported reports.
- Add container deployment, local setup helpers, CI and regression tests.
- Document unverified live providers, lexical fixture retrieval and security limits.

## 0.1.0

- Establish deterministic synthetic data, schema, initial tests and local infrastructure.
