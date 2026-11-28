# Local operations

1. Install locked dependencies with `uv sync --locked` (Python 3.12).
2. Generate local credentials with `uv run python scripts/configure_local.py`.
3. Start `docker compose -p eaa-local up -d --wait db`.
4. Run `analytics-agent init-db`, `seed --replace-synthetic-data`, then `ingest` using uv run.
5. Run offline demos/tests or explicitly configure and enable a model.
6. Start the API with uvicorn or the Compose `app` profile.

The Compose bootstrap script runs only for a fresh PostgreSQL volume. Changing
.env does not change existing role passwords. Apply reviewed SQL migrations/role
changes to persistent databases. Do not delete a data volume to repair a password
mismatch unless you intentionally want to destroy that synthetic environment.

The ingestion role must own business and vector tables for default reader grants
to apply. If a different owner creates a table, review its owner/grants explicitly.
`init-db` creates missing objects and does not migrate existing columns. Future
schema changes require numbered migrations. Current initialization is repeatable.

Health means the API process is alive. Readiness additionally checks business DB,
active embedding configuration and checkpoint storage. It does not contact a model. It does
not use chat capacity, and its result is cached for two seconds.
A failed chat with inference disabled is expected. A model exception is sanitized
in the response; inspect local configuration without printing secrets to logs.

On Windows PGEngine uses the asyncpg driver internally to avoid psycopg's Proactor
loop limitation. The read-only SQL executor remains synchronous psycopg. The
project's check script launches pytest in a fresh interpreter so coverage includes
configuration and workflow imports.

Old `eaa_chunks_*` snapshots are retained for in-flight requests. During an exclusive
maintenance window, inspect `eaa_index_manifest` with the ingestion/admin login and
remove only inactive snapshot tables. Do not run this while readers are executing.
No model tool can inspect or drop these tables. Failed index builds can leave
inactive snapshots; the active corpus remains unchanged.

Sessions expire after `EAA_SESSION_TTL_HOURS` without activity (24 by default). Creating
a session deletes expired ones with their history. If the first turn of a new session
times out, the error body still carries `session_id` and `session_token`, so the client
can fetch the result later.

Session capabilities and checkpoint history are sensitive local state. Keep the
SQLite file/volume private. The app is intended for one process and one worker;
use the documented limits before expanding it. Stop with `docker compose -p eaa-local
--profile app stop` to preserve both data volumes.

Image tags are local-development tags, not immutable supply-chain pins.
