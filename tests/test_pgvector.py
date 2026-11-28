"""Opt-in pgvector snapshot lifecycle and reader-role retrieval."""

import os
from pathlib import Path

import pytest
from sqlalchemy import create_engine

from analytics_agent.fixtures import KeywordEmbeddings
from analytics_agent.rag import PostgresRetriever, load_chunks

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("EAA_RUN_DB_TESTS") != "1", reason="Dedicated PostgreSQL required"
    ),
]


def test_pgvector_snapshot_lifecycle(tmp_path):
    admin = create_engine(os.environ["EAA_TEST_ADMIN_DATABASE_URL"])
    reader = create_engine(os.environ["EAA_TEST_DATABASE_URL"])
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    path = corpus / "policy.md"
    path.write_text("Revenue policy: subtract discounts and refunds. Synthetic.")
    embeddings = KeywordEmbeddings()
    writer = PostgresRetriever(admin, embeddings, "fixture:fixture-keyword-v1", 32)
    searcher = PostgresRetriever(reader, embeddings, "fixture:fixture-keyword-v1", 32)
    try:
        initial = writer.ingest(load_chunks(corpus), reindex=True)
        assert initial["chunks"] == 1
        assert not writer.ingest(load_chunks(corpus))["changed"]
        old = searcher.search("revenue policy")[0]
        assert isinstance(old.metadata["retrieval_distance"], float)
        path.write_text("Revenue policy: subtract refunds, discounts and credits. Synthetic.")
        assert writer.ingest(load_chunks(corpus))["changed"]
        assert searcher.search("revenue policy")[0].id != old.id
        assert searcher.search("revenue policy", filters={"department": "missing"}) == []
    finally:
        # Restore the actual repository corpus as the active local index.
        writer.ingest(load_chunks(Path("data/documents")), reindex=True)
        writer.close()
        searcher.close()
        admin.dispose()
        reader.dispose()


def test_default_service_uses_restricted_database_and_fixed_corpus(tmp_path):
    from analytics_agent.service import AnalyticsService
    from analytics_agent.settings import Settings

    settings = Settings(
        _env_file=None,
        admin_database_url=os.environ["EAA_TEST_ADMIN_DATABASE_URL"],
        database_url=os.environ["EAA_TEST_DATABASE_URL"],
        checkpoint_path=tmp_path / "service.sqlite",
    )
    service = AnalyticsService(settings)
    try:
        assert service.ingest()["chunks"] >= 12
        assert service.ready()
        session, token = service.create_session()
        # Inference is off: no hidden network request or fabricated answer.
        assert service.chat("Count orders in 2024", session, token).status == "failed"
    finally:
        service.close()
