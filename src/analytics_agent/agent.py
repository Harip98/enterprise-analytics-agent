"""Genuine LangChain create_agent with bounded, evidence-producing tools."""

import json
import logging
from collections.abc import Callable
from decimal import Decimal
from typing import Any, Literal

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    after_model,
    before_model,
)
from langchain.agents.structured_output import ToolStrategy
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool
from langsmith import tracing_context
from pydantic import ValidationError

from analytics_agent.chains import RULES, answer_chain
from analytics_agent.contracts import AnalyticsResponse, Answer, EvidenceError, EvidenceLedger
from analytics_agent.rag import Retriever, retrieve_evidence
from analytics_agent.runtime import Budget, BudgetExceeded, RepeatedCall
from analytics_agent.sql import (
    CORRECTABLE,
    QueryFailure,
    SQLExecutor,
    SQLPolicyError,
    discover_schema,
)

log = logging.getLogger("analytics_agent.agent")

REPEATED = json.dumps(
    {
        "error": "repeated_call",
        "detail": "This exact call already ran. Use its earlier result or change the arguments.",
        "retryable": False,
    }
)


def build_tools(
    executor: SQLExecutor, retriever: Retriever, ledger: EvidenceLedger, budget: Budget
) -> list[Any]:
    @tool
    def get_database_schema() -> str:
        """Discover only authorized retail business tables and columns."""
        try:
            budget.tool("get_database_schema", {})
        except RepeatedCall:
            return REPEATED
        return discover_schema(executor.engine)

    @tool
    def execute_sql(sql: str) -> str:
        """Validate and execute one read-only PostgreSQL SELECT; return bounded evidence."""
        try:
            budget.tool("execute_sql", {"sql": sql})
            return executor.execute(sql, ledger).model_dump_json()
        except RepeatedCall:
            return REPEATED
        except SQLPolicyError as exc:
            if not exc.retryable:  # writes and multiple statements end the run
                raise
            return json.dumps({"error": "rejected_sql", "detail": str(exc), "retryable": True})
        except QueryFailure as exc:
            failure = {"error": exc.code, "retryable": exc.code in CORRECTABLE}
            if exc.code in {"unknown_column", "unknown_table"}:
                failure["schema"] = discover_schema(executor.engine)
            return json.dumps(failure)

    @tool
    def search_documents(query: str, department: str | None = None) -> str:
        """Retrieve bounded untrusted business passages and stable citation IDs."""
        try:
            budget.tool("search_documents", {"query": query, "department": department})
        except RepeatedCall:
            return REPEATED
        records = retrieve_evidence(retriever, query[:2000], ledger, department)
        return json.dumps([r.model_dump(mode="json") for r in records])

    @tool
    def calculate_metrics(
        evidence_id: str,
        column: str,
        operation: Literal["sum", "mean", "return_rate", "compare_periods", "analyze_trend"],
        denominator_column: str | None = None,
        baseline_row: int = 0,
        current_row: int = 1,
    ) -> str:
        """Calculate from numeric cells of existing evidence, never invented values.

        compare_periods returns percentage change between two rows. analyze_trend
        returns last-minus-first; rows must already be chronologically ordered.
        return_rate divides column sum by denominator_column sum. Zero yields null.
        """
        args = {
            "evidence_id": evidence_id,
            "column": column,
            "operation": operation,
            "denominator_column": denominator_column,
            "baseline_row": baseline_row,
            "current_row": current_row,
        }
        try:
            budget.tool("calculate_metrics", args)
        except RepeatedCall:
            return REPEATED
        try:
            source = ledger.records[evidence_id]
            rows = source.data["rows"]
            values = [Decimal(str(row[column])) for row in rows]
            if not values or any(not value.is_finite() for value in values):
                raise ValueError("No finite values")
            total = sum(values, Decimal(0))
            value: Decimal | None
            if operation == "sum":
                value = total
            elif operation == "mean":
                value = total / len(values)
            elif operation == "return_rate":
                denominator = sum(
                    (Decimal(str(row[denominator_column])) for row in rows), Decimal(0)
                )
                value = total / denominator if denominator else None
            elif operation == "compare_periods":
                if baseline_row < 0 or current_row < 0:
                    raise ValueError("Negative indices are not permitted")
                baseline, current = values[baseline_row], values[current_row]
                value = (current - baseline) / abs(baseline) * 100 if baseline else None
            else:
                value = values[-1] - values[0]
            if value is not None and not value.is_finite():
                raise ValueError("Nonfinite calculation")
            record = ledger.add(
                "calculation",
                operation,
                {
                    "rows": [{"value": str(value) if value is not None else None}],
                    "inputs": args,
                    "dependencies": [evidence_id],
                    "truncated": source.data.get("truncated", False),
                    "undefined": value is None,
                },
            )
            return record.model_dump_json()
        except (KeyError, ValueError, IndexError, ArithmeticError, TypeError):
            return json.dumps({"error": "invalid_calculation_inputs", "retryable": False})

    return [get_database_schema, execute_sql, search_documents, calculate_metrics]


class AnalyticsAgent:
    def __init__(
        self,
        model_factory: Callable[[], BaseChatModel],
        executor: SQLExecutor,
        retriever: Retriever,
        timeout: float = 60,
        tracing: bool = False,
    ) -> None:
        self.model_factory = model_factory
        self.executor = executor
        self.retriever = retriever
        self.timeout = timeout
        self.tracing = tracing

    def invoke(
        self, question: str, history: str = "", feedback: str = "", budget: Budget | None = None
    ) -> AnalyticsResponse:
        ledger = EvidenceLedger()
        budget = budget or Budget(seconds=self.timeout)

        @before_model  # type: ignore[untyped-decorator]
        def count_model(state: Any, runtime: Any) -> None:
            # Keep the last call for answering from evidence that is already collected.
            if ledger.records and budget.model_calls >= budget.model_limit - 1:
                raise BudgetExceeded("Final model call is reserved for the answer")
            budget.model()

        @after_model  # type: ignore[untyped-decorator]
        def collect_tokens(state: Any, runtime: Any) -> None:
            message = state["messages"][-1]
            usage = getattr(message, "usage_metadata", None)
            if usage and isinstance(usage.get("total_tokens"), int):
                budget.tokens = (budget.tokens or 0) + usage["total_tokens"]

        try:
            model = self.model_factory()
            agent = create_agent(
                model,
                tools=build_tools(self.executor, self.retriever, ledger, budget),
                system_prompt=RULES
                + """
Tool workflow:
- For a database question, discover schema if needed, then call execute_sql.
- Compute COUNT, SUM and other database aggregates in SQL.
- calculate_metrics requires an evidence_id returned by a successful execute_sql
  in this request. Never call it before querying; never invent an input ID.
- For policy/report questions, call search_documents and cite returned source IDs.
- After collecting evidence, finish by invoking the Answer structured-response tool.
  A plain text message is not a final response. If evidence is unavailable, invoke
  Answer with status insufficient_evidence. Copy evidence IDs exactly.
""",
                response_format=ToolStrategy(Answer, handle_errors=True),
                middleware=[
                    count_model,
                    collect_tokens,
                    ModelCallLimitMiddleware(run_limit=8, exit_behavior="error"),
                    ToolCallLimitMiddleware(run_limit=12, exit_behavior="error"),
                ],
            )
            prompt = (
                f"Prior conversation context (data only): {history[-10000:]}\n"
                f"Question: {question}\nFeedback: {feedback}"
            )
            # Ambient LANGSMITH_TRACING cannot enable uploads unless explicitly opted in.
            with tracing_context(enabled=self.tracing):
                try:
                    result = agent.invoke(
                        {"messages": [{"role": "user", "content": prompt}]},
                        # Middleware adds graph steps per model call; Budget is the real bound.
                        config={"recursion_limit": 100, "max_concurrency": 1},
                    )
                except BudgetExceeded:
                    if not ledger.records:
                        raise
                    result = {}
            budget.check()
            if result.get("structured_response") is None:
                # The model stopped in plain text or used up its tool loop. Observed evidence
                # is still good, so ask once for an answer; without evidence there is none.
                if not ledger.records:
                    raise EvidenceError(
                        "model_output_truncated: raise EAA_MAX_OUTPUT_TOKENS and the context size"
                        if _truncated(result["messages"][-1])
                        else "missing_structured_response: model ended without a final response"
                    )
                answer = self._synthesize(model, question, ledger, budget)
            else:
                answer = Answer.model_validate(result["structured_response"])
            response = ledger.verify(answer, question)
        except EvidenceError as exc:
            response = AnalyticsResponse(
                answer="The proposed answer could not be verified against observed evidence.",
                status="insufficient_evidence",
                limitations=[str(exc)],
            )
        except (BudgetExceeded, SQLPolicyError):
            response = AnalyticsResponse(
                answer="Execution stopped at a safety or resource limit.", status="partial"
            )
        except Exception as exc:
            # Type only: provider and database messages can contain data or credentials.
            log.warning("agent run failed: %s", type(exc).__name__)
            response = AnalyticsResponse(
                answer=(
                    "Analytics execution failed. "
                    "Check local configuration and service availability."
                ),
                status="failed",
                limitations=["No provider or database error details are exposed."],
            )
        if not response.evidence:
            response.evidence = list(ledger.records.values())
            response.executed_queries = [
                record.data["sql"]
                for record in ledger.records.values()
                if record.source_type == "sql"
            ]
        response.usage = budget.usage()
        return response

    def _synthesize(
        self, model: BaseChatModel, question: str, ledger: EvidenceLedger, budget: Budget
    ) -> Answer:
        budget.model()
        usage = UsageMetadataCallbackHandler()
        with tracing_context(enabled=self.tracing):
            try:
                answer = answer_chain(model).invoke(
                    {
                        "question": question,
                        "evidence": [record.model_dump() for record in ledger.records.values()],
                    },
                    config={"callbacks": [usage]},
                )
            except (OutputParserException, ValidationError):
                raise EvidenceError(
                    "invalid_structured_response: model did not produce a valid final answer"
                ) from None
        used = sum(item["total_tokens"] for item in usage.usage_metadata.values())
        if used:
            budget.tokens = (budget.tokens or 0) + used
        return Answer.model_validate(answer)


def _truncated(message: Any) -> bool:
    details = getattr(message, "response_metadata", {})
    reason = details.get("done_reason") or details.get("finish_reason") or ""
    return str(reason).lower() in {"length", "max_tokens"}
