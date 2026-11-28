"""Opt-in integration checks against dedicated, bootstrapped PostgreSQL."""

import os
from decimal import Decimal

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import DBAPIError, IntegrityError

from analytics_agent.schema import metadata
from analytics_agent.seed import database_net_revenue, generate, seed_database

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("EAA_RUN_DB_TESTS") != "1",
        reason="Set EAA_RUN_DB_TESTS=1 for dedicated PostgreSQL",
    ),
]


def test_postgres_seed_permissions_and_constraints():
    admin = create_engine(os.environ["EAA_TEST_ADMIN_DATABASE_URL"])
    reader = create_engine(os.environ["EAA_TEST_DATABASE_URL"])
    dataset = generate()
    try:
        metadata.create_all(admin)
        seed_database(admin, dataset)
        assert database_net_revenue(reader) == Decimal(dataset.metrics()["net_revenue"])
        seed_database(admin, dataset)
        assert database_net_revenue(reader) == Decimal(dataset.metrics()["net_revenue"])
        with reader.connect() as connection:
            assert connection.scalar(text("SHOW default_transaction_read_only")) == "on"
        # Turning off transaction read-only must still leave database grants enforced.
        for statement in [
            "DELETE FROM orders",
            "CREATE TABLE public.forbidden (id int)",
            "CREATE TEMP TABLE forbidden (id int)",
            "SELECT * FROM pg_authid",
        ]:
            with pytest.raises(DBAPIError), reader.begin() as connection:
                connection.execute(text("SET TRANSACTION READ WRITE"))
                connection.execute(text(statement))
        with pytest.raises(IntegrityError), admin.begin() as connection:
            connection.execute(text("INSERT INTO orders VALUES (10001, 99999, 1, '2024-01-01')"))
        with pytest.raises(IntegrityError), admin.begin() as connection:
            connection.execute(
                text("UPDATE returns SET refund_amount = refund_amount + 1 WHERE id=1")
            )
    finally:
        admin.dispose()
        reader.dispose()


def test_common_executor_pg_errors_timeout_and_readonly():
    from analytics_agent.sql import QueryFailure, SQLExecutor

    reader = create_engine(os.environ["EAA_TEST_DATABASE_URL"])
    try:
        executor = SQLExecutor(reader, row_limit=2, timeout_ms=10)
        result = executor.execute("SELECT id FROM orders ORDER BY id")
        assert len(result.data["rows"]) == 2 and result.data["truncated"]
        literal = executor.execute(
            "SELECT COUNT(*) AS n FROM regions WHERE name = 'a :b' OR name LIKE 'We%'"
        )
        assert literal.data["rows"] == [{"n": 1}]
        ranked = SQLExecutor(reader, row_limit=2).execute(
            "SELECT TO_CHAR(ordered_at, 'YYYY-MM') AS month, "
            "RANK() OVER (ORDER BY COUNT(*) DESC) AS position FROM orders GROUP BY 1"
        )
        assert len(ranked.data["rows"]) == 2
        with pytest.raises(QueryFailure, match="unknown_column"):
            executor.execute("SELECT nonexistent_column FROM orders")
        with pytest.raises(QueryFailure, match="duplicate_columns"):
            executor.execute("SELECT id AS value, region_id AS value FROM orders")
        with pytest.raises(QueryFailure, match="timeout"):
            executor.execute(
                "SELECT SUM(a.quantity*b.quantity) FROM order_items a "
                "JOIN order_items b ON a.id <> b.id"
            )
    finally:
        reader.dispose()
