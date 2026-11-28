"""Security and behavioral contracts written before SQL implementation."""

import pytest
from sqlalchemy import create_engine

from analytics_agent.schema import metadata
from analytics_agent.seed import generate, seed_database
from analytics_agent.sql import SQLExecutor, SQLPolicyError, validate_sql


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM orders",
        "SELECT 1; SELECT 2",
        "SELECT * INTO copied FROM orders",
        "WITH gone AS (DELETE FROM orders RETURNING *) SELECT * FROM gone",
        "SELECT * FROM pg_catalog.pg_class",
        "SELECT * FROM information_schema.tables",
        "SELECT pg_sleep(10)",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT * FROM orders FOR UPDATE",
        "SELECT * FROM other.orders",
        "SELECT * FROM generate_series(1, 999999999)",
        "SELECT set_config('x','y',false)",
        "SELECT * FROM orders CROSS JOIN orders o2",
        "COPY orders TO '/tmp/x'",
        "WITH orders AS (SELECT * FROM pg_authid) SELECT * FROM orders",
        "SELECT public.pg_sleep(10)",
        "SELECT * FROM orders OFFSET 99999999",
        "SELECT 98765432.10 AS net_revenue",
        "SELECT 98765 AS net_revenue FROM orders",
        "SELECT '98765' AS net_revenue FROM orders",
        "WITH x AS (SELECT 5 AS v FROM orders) SELECT v FROM x",
        "SELECT * FROM orders a JOIN orders b ON TRUE",
        'SELECT * FROM "ORDERS"',
    ],
)
def test_reject_unsafe_sql(sql):
    with pytest.raises(SQLPolicyError):
        validate_sql(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) AS count FROM orders",
        "SELECT region_id, COUNT(*) AS count FROM orders GROUP BY region_id ORDER BY count DESC",
        (
            "WITH totals AS (SELECT SUM(quantity * unit_price - discount_amount) "
            "AS net FROM order_items) SELECT net FROM totals"
        ),
        "SELECT DATE_TRUNC('month', ordered_at) AS month, COUNT(*) FROM orders GROUP BY 1",
        "SELECT o.id FROM orders o JOIN order_items i ON i.order_id = o.id LIMIT 3",
        "SELECT COUNT(*) FROM ORDERS",
        "WITH T AS (SELECT id FROM orders) SELECT COUNT(*) FROM t",
        "SELECT id, RANK() OVER (PARTITION BY region_id ORDER BY ordered_at) AS r FROM orders",
        "SELECT id, LAG(quantity) OVER (ORDER BY id) AS previous FROM order_items",
        "SELECT TO_CHAR(ordered_at, 'YYYY-MM') AS month, COUNT(*) FROM orders GROUP BY 1",
        "SELECT id FROM orders o WHERE EXISTS (SELECT 1 FROM returns r WHERE r.id = o.id)",
        "SELECT 'Q3' AS quarter, COUNT(*) AS orders FROM orders",
    ],
)
def test_accept_supported_analytics(sql):
    assert validate_sql(sql)


def test_only_writes_and_multiple_statements_are_terminal():
    for sql, retryable in [
        ("DELETE FROM orders", False),
        ("SELECT 1; SELECT 2", False),
        ("WITH gone AS (DELETE FROM orders RETURNING *) SELECT * FROM gone", False),
        ("SELECT pg_sleep(10)", True),
        ("SELECT * FROM missing_table", True),
    ]:
        with pytest.raises(SQLPolicyError) as error:
            validate_sql(sql)
        assert error.value.retryable is retryable


def test_colons_and_percent_signs_in_literals_are_data():
    engine = create_engine("sqlite://")
    metadata.create_all(engine)
    seed_database(engine, generate(order_count=5))
    for literal in ["a :b", "100%", "%(name)s"]:
        result = SQLExecutor(engine).execute(
            f"SELECT COUNT(*) AS n FROM regions WHERE name = '{literal}' OR name LIKE 'We%'"
        )
        assert result.data["rows"] == [{"n": 1}]
    engine.dispose()


def test_executor_caps_and_evidence():
    engine = create_engine("sqlite://")
    metadata.create_all(engine)
    seed_database(engine, generate(order_count=20))
    executor = SQLExecutor(engine, row_limit=3)
    result = executor.execute("SELECT id FROM orders ORDER BY id")
    assert len(result.data["rows"]) == 3
    assert result.data["truncated"] is True
    assert result.source_type == "sql"
    assert executor.execute("SELECT COUNT(*) AS total FROM orders").data["rows"][0]["total"] == 20
    engine.dispose()
