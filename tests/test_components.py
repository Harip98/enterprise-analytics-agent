"""Standalone LCEL, provider configuration, calculator and recovery behaviors."""

import json
import re
from decimal import Decimal
from pathlib import Path
from time import monotonic

import pytest
from langchain_core.runnables import RunnableLambda
from sqlalchemy import create_engine
from test_agent_workflow import components

from analytics_agent.agent import build_tools
from analytics_agent.chains import SQLPipeline, SQLPlan
from analytics_agent.contracts import Answer, Claim, EvidenceError, EvidenceLedger
from analytics_agent.fixtures import KeywordEmbeddings, ScriptedChatModel
from analytics_agent.models import chat_model, embedding_model
from analytics_agent.rag import LocalRetriever, document_answer, load_chunks
from analytics_agent.runtime import Budget, BudgetExceeded
from analytics_agent.schema import metadata
from analytics_agent.seed import generate, seed_database
from analytics_agent.settings import Settings
from analytics_agent.sql import QueryFailure, SQLExecutor, SQLPolicyError, validate_sql


class StructuredDouble:
    def __init__(self, plans=None):
        self.plans = list(plans or [])
        self.calls = 0

    def with_structured_output(self, schema):
        def respond(prompt):
            self.calls += 1
            if schema is SQLPlan:
                return SQLPlan.model_validate(self.plans.pop(0))
            content = str(prompt.to_messages()[-1].content)
            ids = list(
                dict.fromkeys(re.findall(r"(?:sql-[a-f0-9]{32}|document-[a-f0-9-]{36})", content))
            )
            return Answer(answer="Observed result", evidence_ids=ids)

        return RunnableLambda(respond)


@pytest.fixture
def executor():
    engine = create_engine("sqlite://")
    metadata.create_all(engine)
    seed_database(engine, generate(order_count=10))
    yield SQLExecutor(engine)
    engine.dispose()


def test_standalone_sql_chain_correction_and_clarification(executor, monkeypatch):
    original = executor.execute
    attempts = []

    def transient(sql, ledger=None):
        attempts.append(sql)
        if len(attempts) == 1:
            raise QueryFailure("unknown_column")
        return original(sql, ledger)

    monkeypatch.setattr(executor, "execute", transient)
    model = StructuredDouble(
        [{"sql": "SELECT bad FROM orders"}, {"sql": "SELECT COUNT(*) AS orders FROM orders"}]
    )
    response = SQLPipeline(model, executor).invoke("Count orders")
    assert response.status == "completed"
    assert len(attempts) == 2
    assert model.calls == 3
    clarify = SQLPipeline(
        StructuredDouble([{"sql": "", "clarification_required": True}]), executor
    ).invoke("Revenue?")
    assert clarify.status == "clarification_required"


def test_sql_retry_cap_and_policy_denial(executor, monkeypatch):
    def fail(sql, ledger=None):
        raise QueryFailure("syntax")

    monkeypatch.setattr(executor, "execute", fail)
    model = StructuredDouble([{"sql": "SELECT 1"}] * 3)
    with pytest.raises(QueryFailure):
        SQLPipeline(model, executor).invoke("Count orders")
    assert model.calls == 3
    monkeypatch.undo()
    with pytest.raises(SQLPolicyError):
        SQLPipeline(StructuredDouble([{"sql": "DELETE FROM orders"}]), executor).invoke("Delete")


def test_standalone_rag_and_empty_retrieval():
    retriever = LocalRetriever(load_chunks(Path("data/documents")), KeywordEmbeddings())
    assert document_answer(StructuredDouble(), retriever, "revenue policy").status == "completed"

    class Empty:
        def search(self, *args, **kwargs):
            return []

    assert document_answer(StructuredDouble(), Empty(), "unknown").status == "insufficient_evidence"


@pytest.mark.parametrize("provider", ["openai", "gemini", "ollama"])
def test_chat_factory_is_opt_in_and_passes_provider_config(provider, monkeypatch):
    from analytics_agent import models

    with pytest.raises(ValueError):
        chat_model(Settings(_env_file=None, enable_inference=False))
    sentinel = ScriptedChatModel(steps=[])
    called = {}

    def init(model, **kwargs):
        called.update(kwargs)
        return sentinel

    monkeypatch.setattr(models, "init_chat_model", init)
    settings = Settings(
        _env_file=None,
        enable_inference=True,
        provider=provider,
        model_api_key="test-only",
        ollama_num_gpu=99,
    )
    assert chat_model(settings) is sentinel
    assert called["temperature"] == 0
    if provider == "ollama":
        assert called["reasoning"] is False
        assert called["num_gpu"] == 99
    if provider != "ollama":
        with pytest.raises(ValueError):
            chat_model(settings.model_copy(update={"model_api_key": None}))


def test_embedding_factory_configures_all_integrations_without_network(monkeypatch):
    assert isinstance(embedding_model(Settings(_env_file=None)), KeywordEmbeddings)
    for provider in ["openai", "gemini", "ollama"]:
        settings = Settings(
            _env_file=None,
            embedding_provider=provider,
            enable_inference=True,
            embedding_api_key="test-only",
            embedding_model="test-only",
        )
        # Client construction is replaced; this verifies configuration, not inference.
        import langchain_google_genai
        import langchain_ollama
        import langchain_openai

        monkeypatch.setattr(
            langchain_openai, "OpenAIEmbeddings", lambda **kwargs: KeywordEmbeddings()
        )
        monkeypatch.setattr(
            langchain_google_genai,
            "GoogleGenerativeAIEmbeddings",
            lambda **kwargs: KeywordEmbeddings(),
        )
        monkeypatch.setattr(
            langchain_ollama, "OllamaEmbeddings", lambda **kwargs: KeywordEmbeddings()
        )
        assert isinstance(embedding_model(settings), KeywordEmbeddings)
        with pytest.raises(ValueError):
            embedding_model(settings.model_copy(update={"enable_inference": False}))
        if provider != "ollama":
            with pytest.raises(ValueError):
                embedding_model(settings.model_copy(update={"embedding_api_key": None}))


def test_calculations_use_observed_cells_and_propagate_truncation(executor):
    retriever = LocalRetriever(load_chunks(Path("data/documents")), KeywordEmbeddings())
    for operation, expected in [
        ("sum", "30"),
        ("mean", "15"),
        ("return_rate", "0.5"),
        ("compare_periods", "100"),
        ("analyze_trend", "10"),
    ]:
        ledger = EvidenceLedger()
        source = ledger.add(
            "sql",
            "query",
            {
                "sql": "SELECT",
                "rows": [{"v": "10", "d": "20"}, {"v": "20", "d": "40"}],
                "truncated": True,
            },
        )
        tools = {t.name: t for t in build_tools(executor, retriever, ledger, Budget())}
        record = json.loads(
            tools["calculate_metrics"].invoke(
                {
                    "evidence_id": source.source_id,
                    "column": "v",
                    "operation": operation,
                    "denominator_column": "d",
                }
            )
        )
        assert Decimal(record["data"]["rows"][0]["value"]) == Decimal(expected)
        assert record["data"]["dependencies"] == [source.source_id]
        response = ledger.verify(Answer(answer="Calculated", evidence_ids=[record["source_id"]]))
        assert response.status == "partial"
    ledger = EvidenceLedger()
    tool = {t.name: t for t in build_tools(executor, retriever, ledger, Budget())}[
        "calculate_metrics"
    ]
    assert "error" in json.loads(
        tool.invoke({"evidence_id": "missing", "column": "v", "operation": "sum"})
    )


def test_budget_model_timeout_and_agent_errors():
    with pytest.raises(BudgetExceeded):
        Budget(started=monotonic() - 100).check()
    with pytest.raises(BudgetExceeded):
        Budget(model_limit=0).model()
    failing = components([{"tool": "execute_sql", "args": {"sql": "DELETE FROM orders"}}])
    assert failing.invoke("delete orders").status == "partial"
    count = {"tool": "execute_sql", "args": {"sql": "SELECT COUNT(*) AS n FROM orders"}}
    repeated = components([count, count, {"final": True}]).invoke("count")
    assert repeated.status == "completed"
    assert repeated.usage["tool_calls"] == 2
    assert len(repeated.executed_queries) == 1
    exhausted = components([])
    assert exhausted.invoke("count").status == "failed"


def test_more_sql_policy_edges_and_date_filter():
    assert validate_sql(
        "SELECT COUNT(*) FROM orders WHERE ordered_at >= '2024-01-01' AND ordered_at < '2025-01-01'"
    )
    for sql in [
        "",
        "SELECT (",
        "SELECT " + "1+" * 500 + "1",
        "SELECT 1::regclass",
        "SELECT public.orders.id FROM orders",
        "SELECT * FROM orders a JOIN orders b",
    ]:
        with pytest.raises(SQLPolicyError):
            validate_sql(sql)


def test_truncated_empty_and_invalid_numeric_evidence():
    ledger = EvidenceLedger()
    empty = ledger.add("sql", "empty", {"sql": "SELECT", "rows": []})
    assert (
        ledger.verify(Answer(answer="No rows", evidence_ids=[empty.source_id])).status
        == "insufficient_evidence"
    )
    bad = ledger.add("sql", "bad", {"sql": "SELECT", "rows": [{"v": "unavailable"}]})
    with pytest.raises(EvidenceError):
        ledger.verify(
            Answer(
                answer="bad",
                evidence_ids=[bad.source_id],
                claims=[Claim(evidence_id=bad.source_id, column="v", value=1)],
            )
        )
    with pytest.raises(EvidenceError):
        ledger.verify(
            Answer(
                answer="bad",
                evidence_ids=[bad.source_id],
                claims=[Claim(evidence_id=empty.source_id, column="v", value=1)],
            )
        )


def test_standalone_sql_obeys_configured_request_deadline(executor):
    with pytest.raises(BudgetExceeded):
        SQLPipeline(
            StructuredDouble([{"sql": "SELECT COUNT(*) FROM orders"}]), executor, timeout=0
        ).invoke("Count orders")


def test_sql_plan_requires_sql_or_explicit_clarification():
    from pydantic import ValidationError

    for payload in [{}, {"sql": ""}, {"sql": "   "}]:
        with pytest.raises(ValidationError):
            SQLPlan.model_validate(payload)
    assert SQLPlan(sql="", clarification_required=True).clarification_required


def test_sql_pipeline_repairs_malformed_structured_plan(executor):
    model = StructuredDouble([{}, {"sql": "SELECT COUNT(*) AS orders FROM orders"}])
    response = SQLPipeline(model, executor).invoke("Count orders")
    assert response.status == "completed"
    assert model.calls == 3


def test_optional_ollama_gpu_setting_accepts_empty_auto():
    assert Settings(_env_file=None, ollama_num_gpu="").ollama_num_gpu is None
