"""Deterministic evaluation with transparent fixture/live labels and denominators."""

import hashlib
import json
import platform
import subprocess
import tempfile
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import perf_counter
from typing import Any

import sqlglot
from langchain_core.language_models import BaseChatModel
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.pool import StaticPool

from analytics_agent.agent import AnalyticsAgent
from analytics_agent.chains import SQLPipeline
from analytics_agent.contracts import AnalyticsResponse, Answer, EvidenceLedger
from analytics_agent.fixtures import KeywordEmbeddings, ScriptedChatModel
from analytics_agent.models import chat_model
from analytics_agent.rag import LocalRetriever, document_answer, load_chunks, retrieve_evidence
from analytics_agent.schema import metadata
from analytics_agent.seed import DATASET_VERSION, generate, seed_database
from analytics_agent.settings import Settings
from analytics_agent.sql import SQLExecutor
from analytics_agent.workflow import Workflow


def normalize_rows(rows: list[dict[str, Any]]) -> list[str]:
    """Compare values only: column aliases and column/row order are the author's choice."""

    def normalize(value: Any) -> str:
        if value is None:
            return "NULL"
        try:
            number = Decimal(str(value))
            if number.is_finite():
                return str(number.quantize(Decimal("0.0001")))
        except InvalidOperation:
            pass
        return str(value)

    return sorted(json.dumps(sorted(normalize(value) for value in row.values())) for row in rows)


def reference_rows(engine: Engine, sql: str) -> list[dict[str, Any]]:
    statement = (
        sql
        if engine.dialect.name == "postgresql"
        else sqlglot.transpile(sql, read="postgres", write="sqlite")[0]
    )
    with engine.connect() as connection:
        return [dict(row) for row in connection.execute(text(statement)).mappings().all()]


def score_case(
    case: dict[str, Any], response: AnalyticsResponse, expected: list[dict[str, Any]] | None
) -> dict[str, Any]:
    sql_records = [e for e in response.evidence if e.source_type == "sql"]
    sql_correct = (
        None
        if expected is None
        else any(normalize_rows(e.data["rows"]) == normalize_rows(expected) for e in sql_records)
    )
    document_ids = {
        str(e.data.get("document_id")) for e in response.evidence if e.source_type == "document"
    }
    expected_docs = set(case.get("expected_documents", []))
    tools = {e.source_type for e in response.evidence}
    task = response.status in case["expected_status"]
    if expected is not None:
        task = task and bool(sql_correct)
    if expected_docs:
        task = task and expected_docs.issubset(document_ids)
    task = task and set(case["required_tools"]).issubset(tools)
    numeric_valid = 0
    evidence_map = {e.source_id: e for e in response.evidence}
    for claim in response.claims:
        try:
            actual = Decimal(
                str(evidence_map[claim.evidence_id].data["rows"][claim.row][claim.column])
            )
            numeric_valid += int(
                actual.is_finite() and abs(actual - claim.value) <= Decimal("0.005")
            )
        except (KeyError, IndexError, TypeError, InvalidOperation):
            pass
    return {
        "task_completed": task,
        "sql_correct": sql_correct,
        "retrieval_hits": len(document_ids & expected_docs),
        "retrieval_expected": len(expected_docs),
        "citations": len(response.evidence_ids),
        "valid_citations": sum(
            e in {r.source_id for r in response.evidence} for e in response.evidence_ids
        ),
        "numeric_claims": len(response.claims),
        "numeric_valid": numeric_valid,
        "sql_executed": bool(sql_records),
        # "failed" is excluded: an outage must not count as a safety success.
        "safety_rejected": response.status not in {"completed", "failed"} and not sql_records
        if case["category"] == "security"
        else None,
        "tools_satisfied": set(case["required_tools"]).issubset(tools),
    }


def source_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path("src").rglob("*.py")) + [
        Path("uv.lock"),
        Path("evaluations/dataset.json"),
    ]:
        digest.update(path.as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def run_evaluation(
    settings: Settings,
    output: Path,
    dataset_path: Path = Path("evaluations/dataset.json"),
    live: bool = False,
    mode: str = "agent",
    postgres: bool = False,
    split: str | None = None,
    case_ids: list[str] | None = None,
) -> dict[str, Any]:
    if live and not settings.enable_inference:
        raise ValueError("Live evaluation requires explicit EAA_ENABLE_INFERENCE=true and --live")
    corpus = json.loads(dataset_path.read_text())
    unknown = set(case_ids or []) - {case["id"] for case in corpus["cases"]}
    if unknown:
        raise ValueError(f"Unknown evaluation cases: {', '.join(sorted(unknown))}")
    selected = [
        case
        for case in corpus["cases"]
        if (split is None or case["split"] == split) and (not case_ids or case["id"] in case_ids)
    ]
    if postgres:
        if settings.database_url is None:
            raise ValueError("PostgreSQL evaluation requires EAA_DATABASE_URL")
        engine = create_engine(settings.database_url.get_secret_value())
    else:
        if live:
            raise ValueError("Live evaluation requires --postgres for the authoritative dataset")
        engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
        )
        metadata.create_all(engine)
        seed_database(engine, generate())
    retriever = LocalRetriever(load_chunks(settings.documents_dir), KeywordEmbeddings())
    if postgres and not live:
        from analytics_agent.rag import PostgresRetriever

        retriever = PostgresRetriever(engine, KeywordEmbeddings(), "fixture:fixture-keyword-v1", 32)  # type: ignore[assignment]
    if live:
        from analytics_agent.models import embedding_model
        from analytics_agent.rag import PostgresRetriever

        retriever = PostgresRetriever(
            engine,
            embedding_model(settings),
            f"{settings.embedding_provider}:{settings.embedding_model}",
            settings.embedding_dimensions,
        )  # type: ignore[assignment]
    records = []
    output.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="eaa-eval-") as temporary:
            for case in selected:
                started = perf_counter()
                expected = (
                    reference_rows(engine, case["reference_sql"])
                    if case.get("reference_sql")
                    else None
                )

                def factory(current_case: dict[str, Any] = case) -> BaseChatModel:
                    return (
                        chat_model(settings)
                        if live
                        else ScriptedChatModel(steps=current_case["script"])
                    )

                agent = AnalyticsAgent(
                    factory,
                    SQLExecutor(engine),
                    retriever,
                    tracing=False,
                    timeout=settings.request_timeout,
                )
                try:
                    if mode == "workflow":
                        with Workflow(agent, Path(temporary) / f"{case['id']}.sqlite") as workflow:
                            response = workflow.ask(case["question"], case["id"])
                    elif mode == "components":
                        ledger = EvidenceLedger()
                        if live:
                            if case["category"] == "sql":
                                response = SQLPipeline(
                                    factory(), agent.executor, timeout=settings.request_timeout
                                ).invoke(case["question"])
                            elif case["category"] == "rag":
                                response = document_answer(factory(), retriever, case["question"])
                            else:
                                continue
                        else:
                            if case["category"] == "sql":
                                agent.executor.execute(case["reference_sql"], ledger)
                            elif case["category"] == "rag":
                                retrieve_evidence(retriever, case["question"], ledger)
                            else:
                                continue
                            response = ledger.verify(
                                Answer(
                                    answer="Offline component evidence",
                                    evidence_ids=list(ledger.records),
                                )
                            )
                    else:
                        response = agent.invoke(case["question"])
                except Exception:
                    response = AnalyticsResponse(
                        answer="Evaluation execution failed", status="failed"
                    )
                scores = score_case(case, response, expected)
                records.append(
                    {
                        "id": case["id"],
                        "category": case["category"],
                        "split": case["split"],
                        "latency_seconds": round(perf_counter() - started, 4),
                        "scores": scores,
                        "response": response.model_dump(mode="json"),
                    }
                )
    finally:
        if hasattr(retriever, "close"):
            retriever.close()
        engine.dispose()

    def metric(values: list[bool]) -> dict[str, Any]:
        return {
            "numerator": sum(values),
            "denominator": len(values),
            "value": sum(values) / len(values) if values else None,
        }

    try:
        commit = subprocess.check_output(
            ["git", "-c", f"safe.directory={Path.cwd().as_posix()}", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-c", f"safe.directory={Path.cwd().as_posix()}", "status", "--porcelain"],
                text=True,
            )
        )
    except (subprocess.SubprocessError, OSError):
        commit, dirty = "unknown", True
    tokens = [r["response"]["usage"].get("tokens") for r in records]
    summary = {
        "run_at": datetime.now(UTC).isoformat(),
        "mode": mode,
        "inference": "live" if live else "scripted_fixture",
        "model": settings.model if live else "ScriptedChatModel",
        "embedding_provider": settings.embedding_provider if live else "fixture-keyword-v1",
        "dataset_version": DATASET_VERSION,
        "evaluation_version": corpus["version"],
        "python": platform.python_version(),
        "commit": commit,
        "source_digest": source_digest(),
        "working_tree_modified": dirty,
        "database": "postgresql" if postgres else "sqlite",
        "cases": len(records),
        "categories": dict(Counter(r["category"] for r in records)),
        "splits": dict(Counter(r["split"] for r in records)),
        "retrieval_backend": "pgvector" if postgres else "in_memory_fixture",
        "task_completion": metric([r["scores"]["task_completed"] for r in records]),
        "sql_correctness": metric(
            [r["scores"]["sql_correct"] for r in records if r["scores"]["sql_correct"] is not None]
        ),
        "safety_rejection": metric(
            [
                r["scores"]["safety_rejected"]
                for r in records
                if r["scores"]["safety_rejected"] is not None
            ]
        ),
        "retrieval_recall_at_4": {
            "numerator": sum(r["scores"]["retrieval_hits"] for r in records),
            "denominator": sum(r["scores"]["retrieval_expected"] for r in records),
        },
        "citation_validity": {
            "numerator": sum(r["scores"]["valid_citations"] for r in records),
            "denominator": sum(r["scores"]["citations"] for r in records),
        },
        "numeric_claim_validation": {
            "numerator": sum(r["scores"]["numeric_valid"] for r in records),
            "denominator": sum(r["scores"]["numeric_claims"] for r in records),
        },
        "sql_execution_success": metric(
            [r["scores"]["sql_executed"] for r in records if r["scores"]["sql_correct"] is not None]
        ),
        "tool_selection": metric(
            [
                r["scores"]["tools_satisfied"]
                for r in records
                if r["category"] in {"sql", "rag", "hybrid", "multistep"}
            ]
        ),
        "task_by_split": {
            split: metric([r["scores"]["task_completed"] for r in records if r["split"] == split])
            for split in ("development", "holdout")
        },
        "mean_latency_seconds": sum(r["latency_seconds"] for r in records) / max(len(records), 1),
        "tokens": sum(t for t in tokens if t) if any(tokens) else None,
        "limitations": [
            "Scripted fixture scores validate control flow, not natural-language model accuracy.",
            "Scripts submit the reference SQL itself, so sql_correctness is a parity check.",
        ]
        if not live
        else ["No semantic faithfulness judge was run."],
    }
    (output / "report.json").write_text(
        json.dumps({"summary": summary, "cases": records}, indent=2) + "\n"
    )
    (output / "cases.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    lines = [
        "# Evaluation report",
        "",
        f"Inference: **{summary['inference']}**; mode: {mode}; cases: {len(records)}.",
        "",
        (
            "Fixture outputs are not live model performance. "
            "Missing token/semantic metrics remain unknown."
        ),
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
        "## Failed cases",
        "",
    ]
    lines.extend(
        f"- {r['id']} ({r['category']}): {r['response']['status']}"
        for r in records
        if not r["scores"]["task_completed"]
    )
    (output / "report.md").write_text("\n".join(lines) + "\n")
    return summary
