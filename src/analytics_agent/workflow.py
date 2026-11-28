"""Durable LangGraph scope, interrupt/resume, verification and bounded recovery."""

import re
import sqlite3
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from analytics_agent.agent import AnalyticsAgent
from analytics_agent.contracts import AnalyticsResponse
from analytics_agent.runtime import Budget


class State(TypedDict, total=False):
    question: str
    context: str
    needs_clarification: bool
    clarification: str
    response: dict[str, Any]
    retries: int
    model_calls: int
    tool_calls: int
    elapsed: float


class Workflow:
    def __init__(self, agent: AnalyticsAgent, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(path), check_same_thread=False)
        self.checkpointer = SqliteSaver(self.connection)
        self.agent = agent
        graph = StateGraph(State)
        graph.add_node("scope", self._scope)
        graph.add_node("clarify", self._clarify)
        graph.add_node("execute", self._execute)
        graph.add_node("verify", self._verify)
        graph.add_node("finish", self._finish)
        graph.add_edge(START, "scope")
        graph.add_conditional_edges(
            "scope", lambda state: "clarify" if state["needs_clarification"] else "execute"
        )
        graph.add_edge("clarify", "execute")
        graph.add_edge("execute", "verify")
        graph.add_conditional_edges("verify", self._route_verification)
        graph.add_edge("finish", END)
        self.graph = graph.compile(checkpointer=self.checkpointer)

    def _scope(self, state: State) -> dict[str, Any]:
        question = state["question"].strip().lower().rstrip("?.!")
        ambiguous = bool(
            re.fullmatch(
                r"(?:(?:compare|analyze|analyse|show)\s+)?(?:performance|sales|results)", question
            )
        )
        return {"needs_clarification": ambiguous}

    def _clarify(self, state: State) -> dict[str, Any]:
        prompt = (
            state.get("clarification") or "Which metric, date range and region should be analyzed?"
        )
        reply = interrupt({"question": prompt})
        if not isinstance(reply, str) or not reply.strip() or len(reply) > 4000:
            raise ValueError("Clarification must be between 1 and 4000 characters")
        return {
            "question": state["question"] + "\nClarification: " + reply,
            "needs_clarification": False,
            "retries": 0,  # a clarification is not a failed evidence attempt
        }

    def _execute(self, state: State) -> dict[str, Any]:
        response = self.agent.invoke(
            state["question"],
            state.get("context", ""),
            (
                "Previous answer lacked verifiable evidence; "
                "acquire the missing evidence or return insufficient_evidence."
            )
            if state.get("retries", 0)
            else "",
            budget=Budget(
                model_limit=max(0, 8 - state.get("model_calls", 0)),
                tool_limit=max(0, 12 - state.get("tool_calls", 0)),
                seconds=max(0.001, self.agent.timeout - state.get("elapsed", 0)),
            ),
        )
        used_models = state.get("model_calls", 0) + response.usage.get("model_calls", 0)
        used_tools = state.get("tool_calls", 0) + response.usage.get("tool_calls", 0)
        elapsed = state.get("elapsed", 0) + response.usage.get("elapsed_seconds", 0)
        response.usage.update(
            model_calls=used_models, tool_calls=used_tools, elapsed_seconds=elapsed
        )
        return {
            "response": response.model_dump(mode="json"),
            "retries": state.get("retries", 0) + 1,
            "model_calls": used_models,
            "tool_calls": used_tools,
            "elapsed": elapsed,
        }

    def _verify(self, state: State) -> dict[str, Any]:
        response = AnalyticsResponse.model_validate(state["response"])
        if response.status == "clarification_required":
            return {"clarification": response.answer, "needs_clarification": True}
        return {}

    def _route_verification(self, state: State) -> str:
        if state.get("needs_clarification"):
            return "clarify"
        if (
            state["response"]["status"] == "insufficient_evidence"
            and "could not be verified" in state["response"]["answer"]
            and state.get("retries", 0) < 2
            and state.get("model_calls", 0) < 8
            and state.get("tool_calls", 0) < 12
        ):
            return "execute"
        return "finish"

    def _finish(self, state: State) -> dict[str, Any]:
        response = AnalyticsResponse.model_validate(state["response"])
        context = (
            state.get("context", "") + f"\nUser: {state['question']}\nAnswer: {response.answer}"
        )
        # Keep structured evidence summaries to support follow-up values and periods.
        context += (
            "\nEvidence: "
            + response.model_dump_json(include={"evidence", "executed_queries"})[:10000]
        )
        return {"context": context[-20000:], "clarification": ""}

    @staticmethod
    def _config(thread: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread}, "recursion_limit": 18}

    def paused(self, thread: str) -> bool:
        """Waiting on the user, as opposed to running or interrupted by a restart."""
        tasks = self.graph.get_state(self._config(thread)).tasks
        return any(task.interrupts for task in tasks)

    def response(self, thread: str) -> dict[str, Any] | None:
        values = self.graph.get_state(self._config(thread)).values
        response: dict[str, Any] | None = values.get("response")
        return response

    def forget(self, thread: str) -> None:
        self.checkpointer.delete_thread(thread)

    def ask(self, question: str, thread: str) -> AnalyticsResponse:
        if self.paused(thread):
            raise ValueError("Session is paused; resume the clarification first")
        result = self.graph.invoke(
            {
                "question": question,
                "retries": 0,
                "needs_clarification": False,
                "model_calls": 0,
                "tool_calls": 0,
                "elapsed": 0,
            },
            self._config(thread),
        )
        return self._response(result)

    def resume(self, clarification: str, thread: str) -> AnalyticsResponse:
        if not self.paused(thread):
            raise ValueError("Session has no pending clarification")
        result = self.graph.invoke(Command(resume=clarification), self._config(thread))
        return self._response(result)

    def _response(self, result: dict[str, Any]) -> AnalyticsResponse:
        if result.get("__interrupt__"):
            return AnalyticsResponse(
                answer=result["__interrupt__"][0].value["question"], status="clarification_required"
            )
        return AnalyticsResponse.model_validate(result["response"])

    def history(self, thread: str) -> str:
        return str(self.graph.get_state(self._config(thread)).values.get("context", ""))

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "Workflow":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
