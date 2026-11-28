"""Initialize data, run standalone chains/agents/workflows, and evaluate locally."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from analytics_agent.schema import metadata
from analytics_agent.seed import generate, seed_database
from analytics_agent.settings import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["preview", "init-db", "seed", "ingest", "ask", "evaluate"]
    )
    parser.add_argument("--replace-synthetic-data", action="store_true")
    parser.add_argument("--question", default="")
    parser.add_argument(
        "--mode", choices=["agent", "workflow", "sql", "rag", "components"], default="workflow"
    )
    parser.add_argument("--fixture-script", type=Path)
    parser.add_argument("--session")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reindex", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--postgres", action="store_true")
    parser.add_argument("--split", choices=["development", "holdout"])
    parser.add_argument("--case", action="append", help="Evaluate only this case ID (repeatable)")
    parser.add_argument("--output", type=Path, default=Path("data/generated/evaluation"))
    args = parser.parse_args()
    settings = Settings()
    if args.command == "preview":
        print(json.dumps(generate(settings.seed, settings.order_count).metrics(), indent=2))
        return
    if args.command == "evaluate":
        from analytics_agent.evaluation import run_evaluation

        if args.live and not settings.enable_inference:
            parser.error("Live inference is disabled. Set EAA_ENABLE_INFERENCE=true in .env first.")
        if args.mode in {"sql", "rag"}:
            parser.error("Use --mode components for standalone SQL/RAG baselines")
        print(
            json.dumps(
                run_evaluation(
                    settings,
                    args.output,
                    live=args.live,
                    mode=args.mode,
                    postgres=args.postgres,
                    split=args.split,
                    case_ids=args.case,
                ),
                indent=2,
            )
        )
        return
    if args.command in {"init-db", "seed"}:
        if settings.admin_database_url is None:
            parser.error("Set EAA_ADMIN_DATABASE_URL to the dedicated synthetic database")
        engine = create_engine(settings.admin_database_url.get_secret_value())
        try:
            if args.command == "init-db":
                metadata.create_all(engine)
            else:
                if not args.replace_synthetic_data:
                    parser.error("seed requires --replace-synthetic-data")
                dataset = generate(settings.seed, settings.order_count)
                seed_database(engine, dataset)
                print(json.dumps(dataset.metrics(), indent=2))
        finally:
            engine.dispose()
        return
    from analytics_agent.agent import AnalyticsAgent
    from analytics_agent.chains import SQLPipeline
    from analytics_agent.contracts import AnalyticsResponse, EvidenceError
    from analytics_agent.fixtures import KeywordEmbeddings, ScriptedChatModel
    from analytics_agent.models import chat_model, embedding_model
    from analytics_agent.rag import LocalRetriever, PostgresRetriever, document_answer, load_chunks
    from analytics_agent.runtime import BudgetExceeded
    from analytics_agent.sql import QueryFailure, SQLExecutor, SQLPolicyError
    from analytics_agent.workflow import Workflow

    if args.command == "ingest":
        if settings.admin_database_url is None:
            parser.error("Set EAA_ADMIN_DATABASE_URL for document ingestion")
        engine = create_engine(settings.admin_database_url.get_secret_value())
        index = PostgresRetriever(
            engine,
            embedding_model(settings),
            f"{settings.embedding_provider}:{settings.embedding_model}",
            settings.embedding_dimensions,
        )
        try:
            result = index.ingest(load_chunks(settings.documents_dir), args.reindex)
            result.update(
                embedding_provider=settings.embedding_provider,
                embedding_model=settings.embedding_model,
                embedding_dimensions=settings.embedding_dimensions,
            )
            print(json.dumps(result, indent=2))
        finally:
            index.close()
            engine.dispose()
        return
    if not args.question.strip() or len(args.question) > 4000:
        parser.error("ask requires --question with 1 to 4000 characters")
    if args.mode == "components":
        parser.error("ask supports --mode agent, workflow, sql or rag")
    if args.fixture_script:
        if args.mode in {"sql", "rag"}:
            parser.error("Fixture scripts support agent and workflow modes")
        steps = json.loads(args.fixture_script.read_text())

        def factory() -> BaseChatModel:
            return ScriptedChatModel(steps=steps)

        engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
        )
        metadata.create_all(engine)
        seed_database(engine, generate(settings.seed, settings.order_count))
        retriever = LocalRetriever(load_chunks(settings.documents_dir), KeywordEmbeddings())
    else:
        if settings.database_url is None:
            parser.error("Set EAA_DATABASE_URL or use an explicit --fixture-script")

        def factory() -> BaseChatModel:
            return chat_model(settings)

        engine = create_engine(
            settings.database_url.get_secret_value(), connect_args={"connect_timeout": 5}
        )
        retriever = PostgresRetriever(
            engine,
            embedding_model(settings),
            f"{settings.embedding_provider}:{settings.embedding_model}",
            settings.embedding_dimensions,
        )  # type: ignore[assignment]
    try:
        executor = SQLExecutor(engine)
        agent = AnalyticsAgent(
            factory, executor, retriever, timeout=settings.request_timeout, tracing=settings.tracing
        )
        if args.mode == "sql":
            response = SQLPipeline(
                factory(), executor, tracing=settings.tracing, timeout=settings.request_timeout
            ).invoke(args.question)
        elif args.mode == "rag":
            response = document_answer(
                factory(), retriever, args.question, tracing=settings.tracing
            )
        elif args.mode == "agent":
            response = agent.invoke(args.question)
        else:
            session = args.session or str(uuid4())
            with Workflow(agent, settings.checkpoint_path) as workflow:
                response = (
                    workflow.resume(args.question, session)
                    if args.resume
                    else workflow.ask(args.question, session)
                )
            print(
                json.dumps(
                    {"session_id": session, "response": response.model_dump(mode="json")}, indent=2
                )
            )
            return
        print(response.model_dump_json(indent=2))
    except (EvidenceError, SQLPolicyError, QueryFailure, BudgetExceeded) as exc:
        failure = AnalyticsResponse(
            answer="No verified answer was produced.", status="failed", limitations=[str(exc)]
        )
        print(failure.model_dump_json(indent=2))
        raise SystemExit(1) from None
    finally:
        if hasattr(retriever, "close"):
            retriever.close()
        engine.dispose()
