# ADR 0001: deterministic foundation before inference

Status: accepted.

Use Python 3.12, SQLAlchemy Core and PostgreSQL 17 with pgvector. Keep exact
Decimal/NUMERIC amounts, fixed 2024 data and a 2025-01-01 reference date. Generate
10,000 orders from seed 42; do not check generated rows into Git.

The ingestion login owns the business tables. The analytics login receives SELECT
only through default privileges. A read-only transaction default and five-second
statement timeout provide additional protection. The reader has no schema CREATE
or database TEMP privilege. PostgreSQL built-in metadata remains visible: future
SQL validation must deny system catalogue queries and unsafe functions.

SQLite is used only for fast offline relational invariants. PostgreSQL tests are
separate and required to validate actual grants and dialect behavior. Future changes get a numbered ADR describing context, decision and tradeoffs.

Bootstrap runs on first initialization of the Compose volume. Existing volumes
require explicit reviewed migrations; changing .env does not rotate existing roles.
