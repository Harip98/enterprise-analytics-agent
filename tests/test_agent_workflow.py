"""Real create_agent and StateGraph execution with scripted model messages."""

from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from analytics_agent.agent import AnalyticsAgent
from analytics_agent.fixtures import KeywordEmbeddings, ScriptedChatModel
from analytics_agent.rag import LocalRetriever, load_chunks
from analytics_agent.schema import metadata
from analytics_agent.seed import generate, seed_database
from analytics_agent.sql import SQLExecutor
from analytics_agent.workflow import Workflow


def components(steps):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    metadata.create_all(engine)
    seed_database(engine, generate(order_count=30))
    retriever = LocalRetriever(load_chunks(Path("data/documents")), KeywordEmbeddings())
    return AnalyticsAgent(lambda: ScriptedChatModel(steps=steps), SQLExecutor(engine), retriever)


def test_hybrid_tools_and_verified_response():
    agent = components(
        [
            {"tool": "execute_sql", "args": {"sql": "SELECT COUNT(*) AS orders FROM orders"}},
            {"tool": "search_documents", "args": {"query": "revenue policy"}},
            {"final": True},
        ]
    )
    response = agent.invoke("How many orders and what is the revenue policy?")
    assert response.status == "completed"
    assert {e.source_type for e in response.evidence} == {"sql", "document"}
    assert response.usage["model_calls"] == 3
    assert len(response.executed_queries) == 1


def test_workflow_clarification_resume_and_isolation(tmp_path):
    agent = components(
        [
            {"tool": "execute_sql", "args": {"sql": "SELECT COUNT(*) AS orders FROM orders"}},
            {"final": True},
        ]
    )
    with Workflow(agent, tmp_path / "state.sqlite") as workflow:
        response = workflow.ask("Compare performance", "alice:one")
        assert response.status == "clarification_required"
        resumed = workflow.resume("Count orders in 2024", "alice:one")
        assert resumed.status == "completed"
        assert "Count orders" in workflow.history("alice:one")
        assert not workflow.history("bob:two")
    with Workflow(agent, tmp_path / "state.sqlite") as workflow:
        assert "Count orders" in workflow.history("alice:one")


def test_unknown_evidence_is_not_completed():
    agent = components([{"answer": {"answer": "fake", "evidence_ids": ["invented"]}}])
    assert agent.invoke("Revenue?").status == "insufficient_evidence"


def test_agent_repairs_malformed_final_response_within_budget():
    agent = components(
        [
            {"tool": "execute_sql", "args": {"sql": "SELECT COUNT(*) AS orders FROM orders"}},
            {"answer": {"answer": "Observed count", "evidence_ids": "must be a list"}},
            {"final": True},
        ]
    )
    response = agent.invoke("Count orders")
    assert response.status == "completed"
    assert response.usage["model_calls"] == 3


def test_unstructured_model_stop_reports_missing_final_response():
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class NoFinalModel(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="Unable to complete"))]
            )

    agent = components([])
    agent.model_factory = lambda: NoFinalModel(steps=[])
    response = agent.invoke("Count orders")
    assert response.status == "insufficient_evidence"
    assert "missing_structured_response" in response.limitations[0]


def test_observed_evidence_can_be_synthesized_after_plaintext_model_stop():
    import re

    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.runnables import RunnableLambda

    from analytics_agent.contracts import Answer

    class PlaintextAfterQuery(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if self._index == 1:
                self._index += 1
                return ChatResult(
                    generations=[ChatGeneration(message=AIMessage(content="Stopped"))]
                )
            return super()._generate(messages, stop, run_manager, **kwargs)

        def with_structured_output(self, schema, **kwargs):
            def respond(prompt):
                ids = list(dict.fromkeys(re.findall(r"sql-[a-f0-9]{32}", str(prompt))))
                return Answer(answer="Observed order count", evidence_ids=ids)

            return RunnableLambda(respond)

    agent = components([])
    agent.model_factory = lambda: PlaintextAfterQuery(
        steps=[{"tool": "execute_sql", "args": {"sql": "SELECT COUNT(*) AS orders FROM orders"}}]
    )
    response = agent.invoke("Count orders")
    assert response.status == "completed"
    assert response.evidence[0].data["rows"][0]["orders"] == 30
    assert response.usage["model_calls"] == 3


def test_rejected_sql_can_be_corrected_but_writes_end_the_run():
    corrected = components(
        [
            {"tool": "execute_sql", "args": {"sql": "SELECT 98765 AS net_revenue"}},
            {"tool": "execute_sql", "args": {"sql": "SELECT COUNT(*) AS orders FROM orders"}},
            {"final": True},
        ]
    ).invoke("Count orders")
    assert corrected.status == "completed"
    assert corrected.executed_queries == ["SELECT COUNT(*) AS orders FROM orders"]
    denied = components(
        [{"tool": "execute_sql", "args": {"sql": "DELETE FROM orders"}}, {"final": True}]
    ).invoke("Delete orders")
    assert denied.status == "partial"
    assert denied.usage["model_calls"] == 1


def test_model_clarification_does_not_consume_the_evidence_retry(tmp_path):
    from analytics_agent.contracts import AnalyticsResponse

    class Asks:
        timeout = 60

        def __init__(self):
            self.feedback = []

        def invoke(self, question, history="", feedback="", budget=None):
            self.feedback.append(bool(feedback))
            if len(self.feedback) == 1:
                return AnalyticsResponse(answer="Which year?", status="clarification_required")
            return AnalyticsResponse(
                answer="The proposed answer could not be verified", status="insufficient_evidence"
            )

    agent = Asks()
    with Workflow(agent, tmp_path / "state.sqlite") as workflow:
        assert workflow.ask("Revenue by region", "one").status == "clarification_required"
        assert workflow.paused("one")
        workflow.resume("2024", "one")
        assert not workflow.paused("one")
    assert agent.feedback == [False, False, True]


def test_wrong_column_returns_schema_and_truncation_is_named(monkeypatch):
    import json

    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from analytics_agent.agent import build_tools
    from analytics_agent.contracts import EvidenceLedger
    from analytics_agent.runtime import Budget
    from analytics_agent.sql import QueryFailure

    agent = components([])

    def unknown(sql, ledger=None):
        raise QueryFailure("unknown_column")

    monkeypatch.setattr(agent.executor, "execute", unknown)
    tools = {
        t.name: t for t in build_tools(agent.executor, agent.retriever, EvidenceLedger(), Budget())
    }
    failure = json.loads(tools["execute_sql"].invoke({"sql": "SELECT order_date FROM orders"}))
    assert failure["retryable"] and "ordered_at" in failure["schema"]

    class Truncated(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            message = AIMessage(content="Thinking", response_metadata={"done_reason": "length"})
            return ChatResult(generations=[ChatGeneration(message=message)])

    agent.model_factory = lambda: Truncated(steps=[])
    assert "model_output_truncated" in agent.invoke("Count orders").limitations[0]


def test_graph_step_limit_does_not_cut_the_model_budget_short():
    queries = [
        {"tool": "execute_sql", "args": {"sql": f"SELECT COUNT(*) AS n FROM orders WHERE id > {i}"}}
        for i in range(6)
    ]
    response = components([*queries, {"final": True}]).invoke("Count orders")
    assert response.status == "completed"
    assert response.usage["model_calls"] == 7


def test_exhausted_tool_loop_still_answers_from_collected_evidence():
    queries = [
        {"tool": "execute_sql", "args": {"sql": f"SELECT COUNT(*) AS n FROM orders WHERE id > {i}"}}
        for i in range(7)
    ]

    class Loops(ScriptedChatModel):
        def with_structured_output(self, schema, **kwargs):
            from langchain_core.runnables import RunnableLambda

            return RunnableLambda(lambda prompt: schema(answer="None", status="partial"))

    agent = components([])
    agent.model_factory = lambda: Loops(steps=queries * 2)
    response = agent.invoke("Count orders")
    assert response.answer == "None"
    assert response.usage["model_calls"] == 8
