"""Local corpus loading and LangChain retrieval, with pgvector snapshot activation."""

import asyncio
import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Protocol
from uuid import NAMESPACE_URL, uuid4, uuid5

import yaml
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_postgres import PGEngine, PGVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import tracing_context
from sqlalchemy import Engine, text

from analytics_agent.chains import answer_chain
from analytics_agent.contracts import AnalyticsResponse, Answer, Evidence, EvidenceLedger


class Retriever(Protocol):
    def search(
        self, query: str, k: int = 4, filters: dict[str, str] | None = None
    ) -> list[Document]: ...


def load_chunks(root: Path) -> list[Document]:
    root = root.resolve(strict=True)
    paths = sorted(p for p in root.iterdir() if p.suffix.lower() in {".md", ".txt", ".pdf"})
    if len(paths) > 100:
        raise ValueError("Corpus exceeds 100 files")
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    chunks: list[Document] = []
    for path in paths:
        if not path.resolve().is_relative_to(root) or path.stat().st_size > 2_000_000:
            raise ValueError("Document is outside the corpus or exceeds 2 MB")
        try:
            pages = (
                PyPDFLoader(str(path)).load()
                if path.suffix.lower() == ".pdf"
                else TextLoader(str(path), encoding="utf-8").load()
            )
            header: dict[str, Any] = {}
            if pages and pages[0].page_content.startswith("---\n"):
                sections = pages[0].page_content.split("---", 2)
                if len(sections) == 3:
                    header = yaml.safe_load(sections[1]) or {}
                    if not isinstance(header, dict):
                        raise ValueError("Frontmatter must be a mapping")
                    pages[0].page_content = sections[2].strip()
            document_id = str(header.get("document_id", path.stem))
            for page in pages:
                page.metadata = {
                    "document_id": document_id,
                    "filename": path.name,
                    "category": str(header.get("category", "general")),
                    "department": str(header.get("department", "general")),
                    "version": str(header.get("version", "1")),
                    "page": int(page.metadata.get("page", 0)) + 1,
                }
            for index, chunk in enumerate(splitter.split_documents(pages)):
                digest = hashlib.sha256(chunk.page_content.encode()).hexdigest()
                chunk.id = str(
                    uuid5(NAMESPACE_URL, f"{document_id}:{chunk.metadata['page']}:{index}:{digest}")
                )
                chunk.metadata.update({"chunk_id": chunk.id, "content_hash": digest})
                chunks.append(chunk)
        except Exception as exc:
            raise ValueError(f"Could not parse document: {path.name}") from exc
    if not chunks or len({c.id for c in chunks}) != len(chunks):
        raise ValueError("Corpus is empty or contains duplicate document identities")
    return chunks


class LocalRetriever:
    """Injectable in-memory LangChain baseline used by offline tests and demos."""

    def __init__(self, documents: list[Document], embeddings: Embeddings) -> None:
        self.store = InMemoryVectorStore(embeddings)
        self.store.add_documents(documents)

    def search(
        self, query: str, k: int = 4, filters: dict[str, str] | None = None
    ) -> list[Document]:
        allowed = filters or {}
        retriever = self.store.as_retriever(
            search_kwargs={
                "k": max(1, min(k, 8)),
                "filter": lambda doc: all(
                    str(doc.metadata.get(key)) == value for key, value in allowed.items()
                ),
            }
        )
        return list(retriever.invoke(query))


class ScoredRetriever(BaseRetriever):
    """Thin standard retriever adapter preserving pgvector cosine distances."""

    store: Any
    k: int = 4
    filters: dict[str, str] | None = None

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        documents: list[Document] = []
        for document, distance in self.store.similarity_search_with_score(
            query, k=self.k, filter=self.filters
        ):
            document.metadata.update(
                retrieval_distance=float(distance),
                score_interpretation="cosine_distance_lower_is_better",
            )
            documents.append(document)
        return documents


class PostgresRetriever:
    """Immutable index snapshots prevent partial/stale active corpus updates.

    Ingestion builds a new table and atomically activates it. Old snapshots are
    retained for in-flight readers and may be removed during scheduled maintenance.
    """

    def __init__(
        self, engine: Engine, embeddings: Embeddings, identity: str, dimensions: int
    ) -> None:
        self.engine = engine
        self.embeddings = embeddings
        self.identity = identity
        self.dimensions = dimensions
        self.pg = PGEngine.from_connection_string(
            url=engine.url.set(drivername="postgresql+asyncpg").render_as_string(
                hide_password=False
            )
        )
        self.lock = threading.RLock()

    def _active(self) -> dict[str, Any] | None:
        with self.engine.connect() as connection:
            if not connection.scalar(text("SELECT to_regclass('public.eaa_index_manifest')")):
                return None
            row = connection.execute(
                text("SELECT config FROM eaa_index_manifest WHERE id=1")
            ).scalar()
        return dict(row) if row else None

    def ingest(self, documents: list[Document], reindex: bool = False) -> dict[str, Any]:
        snapshot = hashlib.sha256(
            json.dumps(sorted((d.id, d.metadata) for d in documents), sort_keys=True).encode()
        ).hexdigest()
        config = {"identity": self.identity, "dimensions": self.dimensions}
        with self.lock:
            active = self._active()
            if (
                active
                and any(active.get(key) != value for key, value in config.items())
                and not reindex
            ):
                raise ValueError("Embedding configuration changed; explicit reindex is required")
            if (
                active
                and active.get("snapshot") == snapshot
                and all(active.get(k) == v for k, v in config.items())
            ):
                return {"changed": False, "chunks": active["chunks"]}
            if len(self.embeddings.embed_query("dimension check")) != self.dimensions:
                raise ValueError("Embedding dimension does not match configuration")
            table = f"eaa_chunks_{uuid4().hex}"
            self.pg.init_vectorstore_table(table_name=table, vector_size=self.dimensions)
            store = PGVectorStore.create_sync(self.pg, self.embeddings, table_name=table)
            store.add_documents(documents, ids=[d.id for d in documents])
            config.update({"table": table, "snapshot": snapshot, "chunks": len(documents)})
            with self.engine.begin() as connection:
                connection.execute(
                    text(
                        "CREATE TABLE IF NOT EXISTS eaa_index_manifest "
                        "(id integer PRIMARY KEY CHECK(id=1), config jsonb NOT NULL)"
                    )
                )
                connection.execute(
                    text(
                        "INSERT INTO eaa_index_manifest VALUES (1, CAST(:config AS jsonb)) "
                        "ON CONFLICT (id) DO UPDATE SET config=EXCLUDED.config"
                    ),
                    {"config": json.dumps(config)},
                )
            return {"changed": True, "chunks": len(documents)}

    def search(
        self, query: str, k: int = 4, filters: dict[str, str] | None = None
    ) -> list[Document]:
        active = self._active()
        if active is None:
            raise ValueError("Documents have not been indexed")
        if active["identity"] != self.identity or active["dimensions"] != self.dimensions:
            raise ValueError("Index embedding configuration mismatch")
        store = PGVectorStore.create_sync(self.pg, self.embeddings, table_name=active["table"])
        # Only permit equality filters over known metadata; raw SQL filters are never accepted.
        if filters and any(
            key not in {"department", "category", "version", "document_id"} for key in filters
        ):
            raise ValueError("Unsupported metadata filter")
        docs = ScoredRetriever(store=store, k=min(max(k, 1), 8), filters=filters).invoke(query)
        return list(docs)

    def close(self) -> None:
        asyncio.run(self.pg.close())


def retrieve_evidence(
    retriever: Retriever, query: str, ledger: EvidenceLedger, department: str | None = None
) -> list[Evidence]:
    documents = retriever.search(query, filters={"department": department} if department else None)
    return [
        ledger.add(
            "document",
            doc.metadata.get("filename", "Document"),
            {"text": doc.page_content[:1200], **doc.metadata},
            source_id=f"document-{doc.id}",
        )
        for doc in documents
    ]


def document_answer(
    model: Any, retriever: Retriever, question: str, tracing: bool = False
) -> AnalyticsResponse:
    with tracing_context(enabled=tracing):
        return _document_answer(model, retriever, question)


def _document_answer(model: Any, retriever: Retriever, question: str) -> AnalyticsResponse:
    ledger = EvidenceLedger()
    records = retrieve_evidence(retriever, question, ledger)
    if not records:
        return AnalyticsResponse(
            answer="No relevant document passages were retrieved.", status="insufficient_evidence"
        )
    answer = Answer.model_validate(
        answer_chain(model).invoke(
            {"question": question, "evidence": [r.model_dump() for r in records]}
        )
    )
    return ledger.verify(answer, question)
