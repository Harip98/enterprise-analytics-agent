"""Resource ownership and persistent session capability checks."""

import hashlib
import secrets
import sqlite3
import threading
import time
from typing import Any
from uuid import uuid4

from sqlalchemy import create_engine, text

from analytics_agent.agent import AnalyticsAgent
from analytics_agent.contracts import AnalyticsResponse
from analytics_agent.models import chat_model, embedding_model
from analytics_agent.rag import PostgresRetriever, load_chunks
from analytics_agent.settings import Settings
from analytics_agent.sql import SQLExecutor
from analytics_agent.workflow import Workflow


class SessionNotFound(ValueError):
    pass


class ServiceBusy(RuntimeError):
    pass


class AnalyticsService:
    def __init__(self, settings: Settings, agent: AnalyticsAgent | None = None) -> None:
        self.settings = settings
        self.owns_agent = agent is None
        if agent is None:
            if settings.database_url is None:
                raise ValueError("EAA_DATABASE_URL must be configured")
            engine = create_engine(
                settings.database_url.get_secret_value(),
                pool_pre_ping=True,
                connect_args={"connect_timeout": 5},
            )
            retriever = PostgresRetriever(
                engine,
                embedding_model(settings),
                f"{settings.embedding_provider}:{settings.embedding_model}",
                settings.embedding_dimensions,
            )
            agent = AnalyticsAgent(
                lambda: chat_model(settings),
                SQLExecutor(engine),
                retriever,
                timeout=settings.request_timeout,
                tracing=settings.tracing,
            )
        self.agent = agent
        self.workflow = Workflow(agent, settings.checkpoint_path)
        self.connection = sqlite3.connect(str(settings.checkpoint_path), check_same_thread=False)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS api_sessions "
            "(id TEXT PRIMARY KEY, token_hash TEXT NOT NULL, turns INTEGER NOT NULL DEFAULT 0,"
            " last_used REAL NOT NULL DEFAULT 0)"
        )
        columns = {row[1] for row in self.connection.execute("PRAGMA table_info(api_sessions)")}
        if "last_used" not in columns:  # state files created before sessions expired
            self.connection.execute(
                "ALTER TABLE api_sessions ADD COLUMN last_used REAL NOT NULL DEFAULT 0"
            )
            self.connection.execute("UPDATE api_sessions SET last_used=?", (time.time(),))
        self.connection.commit()
        self.lock = threading.RLock()
        self.session_locks: dict[str, threading.Lock] = {}

    def _cutoff(self) -> float:
        return time.time() - self.settings.session_ttl_hours * 3600

    def delete_session(self, session: str) -> None:
        with self.lock:
            self.connection.execute("DELETE FROM api_sessions WHERE id=?", (session,))
            self.connection.commit()
            self.session_locks.pop(session, None)
            self.workflow.forget(session)

    def _expire_sessions(self) -> None:
        expired = self.connection.execute(
            "SELECT id FROM api_sessions WHERE last_used < ?", (self._cutoff(),)
        ).fetchall()
        for (session,) in expired:
            lock = self.session_locks.get(session)
            if lock is None or not lock.locked():  # never drop a session mid-request
                self.delete_session(session)

    def create_session(self) -> tuple[str, str]:
        with self.lock:
            self._expire_sessions()
            count = self.connection.execute("SELECT COUNT(*) FROM api_sessions").fetchone()[0]
            if count >= self.settings.max_sessions:
                raise ServiceBusy("Session capacity reached")
            session, token = str(uuid4()), secrets.token_urlsafe(32)
            self.connection.execute(
                "INSERT INTO api_sessions(id,token_hash,last_used) VALUES (?,?,?)",
                (session, hashlib.sha256(token.encode()).hexdigest(), time.time()),
            )
            self.connection.commit()
            return session, token

    def authorize(self, session: str, token: str | None) -> None:
        with self.lock:
            row = self.connection.execute(
                "SELECT token_hash FROM api_sessions WHERE id=? AND last_used >= ?",
                (session, self._cutoff()),
            ).fetchone()
        if (
            row is None
            or token is None
            or not secrets.compare_digest(row[0], hashlib.sha256(token.encode()).hexdigest())
        ):
            raise SessionNotFound("Session not found")

    def chat(
        self, question: str, session: str, token: str, resume: bool = False
    ) -> AnalyticsResponse:
        self.authorize(session, token)
        with self.lock:
            lock = self.session_locks.setdefault(session, threading.Lock())
            row = self.connection.execute(
                "SELECT turns FROM api_sessions WHERE id=?", (session,)
            ).fetchone()
            if row is None:
                raise SessionNotFound("Session not found")
            if row[0] >= 50 or not lock.acquire(blocking=False):
                raise ServiceBusy("Session is busy or its turn limit was reached")
        try:
            response = (
                self.workflow.resume(question, session)
                if resume
                else self.workflow.ask(question, session)
            )
            with self.lock:
                self.connection.execute(
                    "UPDATE api_sessions SET turns=turns+1, last_used=? WHERE id=?",
                    (time.time(), session),
                )
                self.connection.commit()
            return response
        finally:
            lock.release()

    def status(self, session: str, token: str) -> dict[str, Any]:
        self.authorize(session, token)
        return {
            "session_id": session,
            "paused": self.workflow.paused(session),
            "response": self.workflow.response(session),
        }

    def ready(self) -> bool:
        try:
            with self.agent.executor.engine.connect() as connection:
                connection.execute(text("SELECT 1 FROM orders LIMIT 1"))
            with self.lock:
                self.connection.execute("SELECT 1")
            if isinstance(self.agent.retriever, PostgresRetriever):
                active = self.agent.retriever._active()
                return bool(
                    active
                    and active["identity"] == self.agent.retriever.identity
                    and active["dimensions"] == self.agent.retriever.dimensions
                )
            return True
        except Exception:
            return False

    def ingest(self, reindex: bool = False) -> dict[str, Any]:
        settings = self.settings
        if settings.admin_database_url is None:
            raise ValueError("Ingestion database is not configured")
        engine = create_engine(
            settings.admin_database_url.get_secret_value(), connect_args={"connect_timeout": 5}
        )
        retriever = PostgresRetriever(
            engine,
            embedding_model(settings),
            f"{settings.embedding_provider}:{settings.embedding_model}",
            settings.embedding_dimensions,
        )
        try:
            return retriever.ingest(load_chunks(settings.documents_dir), reindex=reindex)
        finally:
            retriever.close()
            engine.dispose()

    def close(self) -> None:
        self.workflow.close()
        self.connection.close()
        if self.owns_agent:
            if isinstance(self.agent.retriever, PostgresRetriever):
                self.agent.retriever.close()
            self.agent.executor.engine.dispose()
