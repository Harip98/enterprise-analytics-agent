"""Authenticated local API with explicit session capabilities and bounded work."""

import asyncio
import logging
import secrets
from contextlib import asynccontextmanager
from time import monotonic
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from analytics_agent.service import AnalyticsService, ServiceBusy, SessionNotFound
from analytics_agent.settings import Settings

log = logging.getLogger("analytics_agent.api")


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=64)

    @field_validator("question")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must not be blank")
        return value.strip()


class ResumeRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    clarification: str = Field(min_length=1, max_length=4000)

    @field_validator("clarification")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Clarification must not be blank")
        return value.strip()


class IngestRequest(BaseModel):
    reindex: bool = False


class NewSessionError(HTTPException):
    """The first turn failed after its session was created; return the credentials."""

    def __init__(self, error: HTTPException, session: str, token: str) -> None:
        super().__init__(error.status_code, error.detail)
        self.session = {"session_id": session, "session_token": token}


class LimitBody:
    """ASGI receive wrapper enforces the limit on streamed bodies as well."""

    def __init__(self, app: Any, maximum: int = 32768) -> None:
        self.app, self.maximum = app, maximum

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        size = 0
        messages = []
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            size += len(message.get("body", b""))
            if size > self.maximum:
                response = JSONResponse({"detail": "Request body exceeds 32 KiB"}, status_code=413)
                await response(scope, receive, send)
                return
            messages.append(message)
            if not message.get("more_body", False):
                break

        async def replay() -> Any:
            return messages.pop(0) if messages else await receive()

        await self.app(scope, replay, send)


def create_app(
    settings: Settings | None = None, service: AnalyticsService | None = None
) -> FastAPI:
    settings = settings or Settings()
    if settings.api_key is None or len(settings.api_key.get_secret_value()) < 32:
        raise ValueError("Set EAA_API_KEY to at least 32 characters")
    if settings.admin_api_key and (
        len(settings.admin_api_key.get_secret_value()) < 32
        or settings.admin_api_key == settings.api_key
    ):
        raise ValueError("Admin API key must be distinct and at least 32 characters")
    current = service
    slots = asyncio.Semaphore(settings.max_concurrent)
    readiness = asyncio.Lock()
    last_ready: tuple[float, bool] = (float("-inf"), False)
    tasks: set[asyncio.Task[Any]] = set()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        nonlocal current
        current = current or AnalyticsService(settings)
        yield
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.to_thread(current.close)

    app = FastAPI(title="Enterprise Analytics Agent", version="1.1.0", lifespan=lifespan)
    app.add_middleware(LimitBody)

    @app.middleware("http")
    async def request_id(request: Request, call_next: Any) -> Any:
        request.state.request_id = uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        log.info(
            "request=%s method=%s status=%s",
            request.state.request_id,
            request.method,
            response.status_code,
        )
        return response

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            {
                "detail": exc.detail,
                "request_id": request.state.request_id,
                **(exc.session if isinstance(exc, NewSessionError) else {}),
            },
            status_code=exc.status_code,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            {"detail": "Invalid request fields", "request_id": request.state.request_id},
            status_code=422,
        )

    def authenticate(key: str | None, admin: bool = False) -> None:
        expected = settings.admin_api_key if admin else settings.api_key
        if (
            expected is None
            or key is None
            or not secrets.compare_digest(key.encode(), expected.get_secret_value().encode())
        ):
            raise HTTPException(403 if admin else 401, "Invalid credentials")

    async def work(function: Any, *args: Any) -> Any:
        assert current is not None
        if slots.locked():
            raise HTTPException(429, "Service capacity reached")
        await slots.acquire()
        task = asyncio.create_task(asyncio.to_thread(function, *args))
        tasks.add(task)

        def finished(done: asyncio.Task[Any]) -> None:
            tasks.discard(done)
            slots.release()
            if not done.cancelled():
                done.exception()  # retrieve exceptions even after a request timeout

        task.add_done_callback(finished)
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=settings.request_timeout)
        except TimeoutError:
            raise HTTPException(504, "Request deadline exceeded") from None
        except SessionNotFound:
            raise HTTPException(404, "Session not found") from None
        except ServiceBusy:
            raise HTTPException(429, "Service or session capacity reached") from None
        except ValueError:
            raise HTTPException(409, "Request conflicts with session or index state") from None
        except Exception:
            raise HTTPException(503, "Analytics dependency unavailable") from None

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/ready")
    async def ready() -> Any:
        # Separate from chat slots, so a busy service still reports ready. Serialized and
        # briefly cached because this endpoint is unauthenticated.
        nonlocal last_ready
        assert current is not None
        async with readiness:
            if monotonic() - last_ready[0] > 2:
                last_ready = (monotonic(), await asyncio.to_thread(current.ready))
        good = last_ready[1]
        return JSONResponse(
            {"status": "ready" if good else "unavailable"}, status_code=200 if good else 503
        )

    @app.post("/v1/chat")
    async def chat(
        body: ChatRequest,
        x_api_key: str | None = Header(default=None),
        x_session_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        authenticate(x_api_key)
        assert current is not None
        session, token = body.session_id, x_session_token
        new_token = None
        if session is None:
            session, token = await work(current.create_session)
            new_token = token
        try:
            response = await work(current.chat, body.question, session, token or "")
        except HTTPException as error:
            if new_token is None:
                raise
            if error.status_code == 429:  # nothing ran, so do not leave an orphan
                await asyncio.to_thread(current.delete_session, session)
                raise
            raise NewSessionError(error, session, new_token) from None
        return {
            "session_id": session,
            "session_token": new_token,
            "response": response.model_dump(mode="json"),
        }

    @app.post("/v1/chat/resume")
    async def resume(
        body: ResumeRequest,
        x_api_key: str | None = Header(default=None),
        x_session_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        authenticate(x_api_key)
        assert current is not None
        response = await work(
            current.chat, body.clarification, body.session_id, x_session_token or "", True
        )
        return {"session_id": body.session_id, "response": response.model_dump(mode="json")}

    @app.get("/v1/sessions/{session_id}")
    async def session_status(
        session_id: str,
        x_api_key: str | None = Header(default=None),
        x_session_token: str | None = Header(default=None),
    ) -> Any:
        authenticate(x_api_key)
        assert current is not None
        return await work(current.status, session_id[:64], x_session_token or "")

    @app.post("/v1/documents/ingest")
    async def ingest(body: IngestRequest, x_api_key: str | None = Header(default=None)) -> Any:
        authenticate(x_api_key, admin=True)
        assert current is not None
        return await work(current.ingest, body.reindex)

    return app
