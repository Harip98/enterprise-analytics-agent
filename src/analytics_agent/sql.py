"""Conservative SELECT policy and bounded read-only execution."""

from decimal import Decimal, InvalidOperation
from time import perf_counter
from typing import Any

import sqlglot
from langchain_community.utilities import SQLDatabase
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.scope import Scope, traverse_scope

from analytics_agent.contracts import Evidence, EvidenceLedger
from analytics_agent.schema import metadata

TABLES = frozenset(metadata.tables)
FUNCTIONS = frozenset(
    {
        "SUM",
        "AVG",
        "COUNT",
        "MIN",
        "MAX",
        "ROUND",
        "COALESCE",
        "NULLIF",
        "DATE_TRUNC",
        "TIMESTAMP_TRUNC",
        "EXTRACT",
        "CAST",
        "ABS",
        "CASE",
        "IF",
        "LOWER",
        "UPPER",
        "SUBSTRING",
        "CONCAT",
        "GREATEST",
        "LEAST",
        "TO_CHAR",
        "TIME_TO_STR",
        "RANK",
        "DENSE_RANK",
        "ROW_NUMBER",
        "LAG",
        "LEAD",
    }
)
NODES = frozenset(
    {
        "Select",
        "Union",
        "From",
        "Table",
        "Identifier",
        "Column",
        "Star",
        "Alias",
        "Literal",
        "Null",
        "Boolean",
        "Paren",
        "Subquery",
        "With",
        "CTE",
        "TableAlias",
        "Join",
        "Where",
        "Group",
        "Having",
        "Order",
        "Ordered",
        "Limit",
        "Distinct",
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Mod",
        "Neg",
        "EQ",
        "NEQ",
        "GT",
        "GTE",
        "LT",
        "LTE",
        "And",
        "Or",
        "Not",
        "In",
        "Between",
        "Is",
        "Like",
        "ILike",
        "Case",
        "If",
        "DataType",
        "DataTypeParam",
        "Var",
        "Interval",
        "Tuple",
        "Exists",
        "Filter",
        "Window",
        "WindowSpec",
    }
)


CORRECTABLE = frozenset({"syntax", "unknown_column", "unknown_table", "duplicate_columns"})


class SQLPolicyError(ValueError):
    """A rejected statement; it never executes, whether or not it may be corrected."""

    def __init__(self, message: str, retryable: bool = True) -> None:
        self.retryable = retryable
        super().__init__(message)


class QueryFailure(RuntimeError):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def _is_numeric_constant(projection: exp.Expression) -> bool:
    """True when a selected number comes from the query text instead of stored data."""
    if projection.find(exp.Column, exp.Star, exp.Count, exp.Subquery, exp.Window):
        return False
    for literal in projection.find_all(exp.Literal):
        try:
            Decimal(str(literal.this))
        except InvalidOperation:
            continue
        return True
    return False


def validate_sql(sql: str) -> str:
    if not sql.strip() or len(sql) > 12000:
        raise SQLPolicyError("SQL must be nonempty and at most 12000 characters")
    try:
        statements = sqlglot.parse(sql, read="postgres")
    except SqlglotError as exc:
        raise SQLPolicyError("SQL could not be parsed") from exc
    if len(statements) != 1 or not isinstance(statements[0], (exp.Select, exp.Union)):
        raise SQLPolicyError("Only one SELECT statement is allowed", retryable=False)
    # PostgreSQL folds unquoted identifiers to lowercase; compare names the same way.
    tree = normalize_identifiers(statements[0], dialect="postgres")
    nodes = list(tree.walk())
    if len(nodes) > 250 or len(list(tree.find_all(exp.Join))) > 6:
        raise SQLPolicyError("Query exceeds complexity budget")
    for node in nodes:
        if type(node).__name__ in NODES:
            pass
        elif isinstance(node, exp.Func):
            name = node.name.upper() if isinstance(node, exp.Anonymous) else node.sql_name()
            if name not in FUNCTIONS:
                raise SQLPolicyError(f"Unapproved function: {name[:40]}")
        else:
            raise SQLPolicyError(
                f"Unsupported SQL construct: {type(node).__name__}",
                retryable=not isinstance(node, (exp.DML, exp.DDL, exp.Command)),
            )
        if isinstance(node, exp.DataType) and node.sql(dialect="postgres").split("(")[0] not in {
            "INT",
            "BIGINT",
            "SMALLINT",
            "DECIMAL",
            "NUMERIC",
            "DOUBLE PRECISION",
            "REAL",
            "TEXT",
            "VARCHAR",
            "DATE",
            "TIMESTAMP",
            "BOOLEAN",
        }:
            raise SQLPolicyError("Unsupported cast type")
        if isinstance(node, exp.Column) and (node.catalog or node.db):
            raise SQLPolicyError("Qualified column namespaces are not permitted")
        if isinstance(node, exp.Join):
            condition = node.args.get("on")
            if node.args.get("kind") == "CROSS" or not (
                node.args.get("using") or (condition and condition.find(exp.Column))
            ):
                raise SQLPolicyError("Joins require an explicit condition on columns")
        if (
            isinstance(node, exp.Select)
            and not isinstance(node.parent, exp.Exists)
            and any(_is_numeric_constant(item) for item in node.expressions)
        ):
            raise SQLPolicyError("Selected numbers must come from table data, not constants")
        if isinstance(node, exp.Table):
            if (
                not isinstance(node.this, exp.Identifier)
                or node.catalog
                or node.db not in ("", "public")
            ):
                raise SQLPolicyError("Unauthorized table namespace")
    # Scope-aware sources distinguish CTE aliases from physical tables.
    reads_table = False
    for scope in traverse_scope(tree):
        for source in scope.sources.values():
            if isinstance(source, Scope):
                continue
            if isinstance(source, exp.Table):
                if source.name not in TABLES:
                    raise SQLPolicyError("Unauthorized table")
                reads_table = True
    if not reads_table:
        raise SQLPolicyError("Query must read at least one business table")
    return str(tree.sql(dialect="postgres"))


def discover_schema(engine: Engine) -> str:
    database = SQLDatabase(
        engine, include_tables=sorted(TABLES), sample_rows_in_table_info=0, view_support=False
    )
    return str(database.get_table_info())


class SQLExecutor:
    def __init__(self, engine: Engine, row_limit: int = 100, timeout_ms: int = 5000) -> None:
        self.engine = engine
        self.row_limit = row_limit
        self.timeout_ms = timeout_ms

    def execute(self, sql: str, ledger: EvidenceLedger | None = None) -> Evidence:
        safe = validate_sql(sql)
        if self.engine.dialect.name == "sqlite":
            safe = str(sqlglot.parse_one(safe, read="postgres").sql(dialect="sqlite"))
        started = perf_counter()
        try:
            with self.engine.connect() as connection, connection.begin():
                if self.engine.dialect.name == "postgresql":
                    connection.execute(text("SET TRANSACTION READ ONLY"))
                    connection.execute(
                        text("SELECT set_config('statement_timeout', :timeout, true)"),
                        {"timeout": str(self.timeout_ms)},
                    )
                # Raw execution: text() would treat ":name" inside literals as a parameter.
                cursor = connection.exec_driver_sql(
                    safe, execution_options={"stream_results": True, "no_parameters": True}
                )
                columns = list(cursor.keys())
                # Duplicate aliases would make dictionary-based evidence ambiguous.
                if len(columns) != len(set(columns)):
                    raise QueryFailure("duplicate_columns")
                fetched = cursor.fetchmany(self.row_limit + 1)
                rows: list[dict[str, Any]] = []
                for row in fetched[: self.row_limit]:
                    values = dict(zip(columns, row, strict=True))
                    rows.append(
                        {
                            key: value
                            if value is None or isinstance(value, (str, int, bool))
                            else str(value)
                            for key, value in values.items()
                        }
                    )
        except DBAPIError as exc:
            code = getattr(exc.orig, "sqlstate", None)
            classification = {
                "42703": "unknown_column",
                "42P01": "unknown_table",
                "42601": "syntax",
                "57014": "timeout",
                "42501": "denied",
            }
            raise QueryFailure(classification.get(str(code), "database_unavailable")) from None
        return (ledger or EvidenceLedger()).add(
            "sql",
            "Validated read-only query",
            {
                "sql": safe,
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "truncated": len(fetched) > self.row_limit,
                "duration_ms": round((perf_counter() - started) * 1000, 3),
            },
        )
