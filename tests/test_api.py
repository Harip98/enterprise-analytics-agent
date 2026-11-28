"""Authenticated end-to-end API journeys with actual graph/tools and fixture model."""

from fastapi.testclient import TestClient
from test_agent_workflow import components

from analytics_agent.api import create_app
from analytics_agent.service import AnalyticsService
from analytics_agent.settings import Settings

CHAT_KEY = "c" * 32
ADMIN_KEY = "a" * 32


def client_for(tmp_path, **options):
    settings = Settings(
        _env_file=None,
        api_key=CHAT_KEY,
        checkpoint_path=tmp_path / "state.sqlite",
        **{"admin_api_key": ADMIN_KEY, **options},
    )
    agent = components(
        [
            {"tool": "execute_sql", "args": {"sql": "SELECT COUNT(*) AS orders FROM orders"}},
            {"final": True},
        ]
    )
    service = AnalyticsService(settings, agent=agent)
    return TestClient(create_app(settings, service))


def test_auth_chat_session_capability_and_resume(tmp_path):
    with client_for(tmp_path) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/v1/chat", json={"question": "Count orders"}).status_code == 401
        headers = {"X-API-Key": CHAT_KEY}
        first = client.post("/v1/chat", headers=headers, json={"question": "Compare performance"})
        assert first.status_code == 200, first.text
        body = first.json()
        assert body["response"]["status"] == "clarification_required"
        session = body["session_id"]
        assert client.get(f"/v1/sessions/{session}", headers=headers).status_code == 404
        headers["X-Session-Token"] = body["session_token"]
        response = client.post(
            "/v1/chat/resume",
            headers=headers,
            json={"session_id": session, "clarification": "Count orders in 2024"},
        )
        assert response.status_code == 200, response.text
        assert response.json()["response"]["status"] == "completed"
        assert client.get(f"/v1/sessions/{session}", headers=headers).status_code == 200
        assert client.post("/v1/documents/ingest", headers=headers, json={}).status_code == 403
        assert client.post("/v1/chat", headers=headers, json={"question": " "}).status_code == 422
        assert client.post("/v1/chat", headers=headers, content=b"x" * 40000).status_code == 413


def test_ready_and_invalid_sessions(tmp_path):
    with client_for(tmp_path) as client:
        assert client.get("/ready").status_code == 200
        headers = {"X-API-Key": CHAT_KEY, "X-Session-Token": "wrong"}
        result = client.post(
            "/v1/chat", headers=headers, json={"question": "Count orders", "session_id": "missing"}
        )
        assert result.status_code == 404
        assert "request_id" in result.json()


def test_session_capabilities_do_not_cross_sessions(tmp_path):
    with client_for(tmp_path) as client:
        headers = {"X-API-Key": CHAT_KEY}
        first = client.post(
            "/v1/chat", headers=headers, json={"question": "Compare performance"}
        ).json()
        second = client.post(
            "/v1/chat", headers=headers, json={"question": "Compare performance"}
        ).json()
        headers["X-Session-Token"] = first["session_token"]
        assert (
            client.get(f"/v1/sessions/{second['session_id']}", headers=headers).status_code == 404
        )
        headers["X-Session-Token"] = second["session_token"]
        assert (
            client.get(f"/v1/sessions/{second['session_id']}", headers=headers).status_code == 200
        )


def test_timeout_keeps_the_worker_slot_reserved(tmp_path):
    import asyncio
    import threading

    from httpx import ASGITransport, AsyncClient
    from test_agent_workflow import components

    from analytics_agent.contracts import AnalyticsResponse
    from analytics_agent.service import AnalyticsService

    settings = Settings(
        _env_file=None,
        api_key=CHAT_KEY,
        admin_api_key=ADMIN_KEY,
        checkpoint_path=tmp_path / "timeout.sqlite",
        request_timeout=0.2,
        max_concurrent=1,
    )
    service = AnalyticsService(settings, agent=components([]))
    release = threading.Event()

    def blocked(*args):
        release.wait(timeout=10)
        return AnalyticsResponse(answer="finished", status="insufficient_evidence")

    service.chat = blocked
    session, token = service.create_session()
    app = create_app(settings, service)

    async def scenario():
        async with app.router.lifespan_context(app):
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                headers = {"X-API-Key": CHAT_KEY, "X-Session-Token": token}
                try:
                    first = await client.post(
                        "/v1/chat",
                        headers=headers,
                        json={"question": "Count orders", "session_id": session},
                    )
                    second = await client.post(
                        "/v1/chat",
                        headers=headers,
                        json={"question": "Count orders", "session_id": session},
                    )
                finally:
                    release.set()
                assert first.status_code == 504
                assert second.status_code == 429

    try:
        asyncio.run(scenario())
    finally:
        release.set()


def test_blank_admin_key_disables_ingestion(tmp_path):
    with client_for(tmp_path, admin_api_key="") as client:
        for key in ["", CHAT_KEY]:
            response = client.post("/v1/documents/ingest", headers={"X-API-Key": key}, json={})
            assert response.status_code == 403


def test_non_ascii_key_is_rejected_cleanly(tmp_path):
    with client_for(tmp_path) as client:
        response = client.post("/v1/chat", headers={"X-API-Key": b"\xe9"}, json={"question": "x"})
        assert response.status_code == 401


def test_expired_sessions_release_capacity_and_history(tmp_path):
    settings = Settings(
        _env_file=None, api_key=CHAT_KEY, checkpoint_path=tmp_path / "ttl.sqlite", max_sessions=1
    )
    service = AnalyticsService(settings, agent=components([]))
    with TestClient(create_app(settings, service)) as client:
        headers = {"X-API-Key": CHAT_KEY}
        question = {"question": "Compare performance"}
        first = client.post("/v1/chat", headers=headers, json=question).json()
        assert client.post("/v1/chat", headers=headers, json=question).status_code == 429
        service.connection.execute("UPDATE api_sessions SET last_used = 1")
        service.connection.commit()
        old = {**headers, "X-Session-Token": first["session_token"]}
        url = f"/v1/sessions/{first['session_id']}"
        assert client.get(url, headers=old).status_code == 404
        assert client.post("/v1/chat", headers=headers, json=question).status_code == 200
        assert not service.workflow.paused(first["session_id"])


def test_state_files_without_expiry_are_upgraded(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite"
    with sqlite3.connect(path) as old:
        old.execute(
            "CREATE TABLE api_sessions (id TEXT PRIMARY KEY, token_hash TEXT NOT NULL, "
            "turns INTEGER NOT NULL DEFAULT 0)"
        )
        old.execute("INSERT INTO api_sessions(id, token_hash) VALUES ('kept', 'hash')")
    old.close()
    settings = Settings(_env_file=None, checkpoint_path=path)
    service = AnalyticsService(settings, agent=components([]))
    service.create_session()
    count = service.connection.execute("SELECT COUNT(*) FROM api_sessions").fetchone()[0]
    service.close()
    assert count == 2


def test_slow_first_turn_returns_credentials_and_stays_ready(tmp_path):
    import threading

    from analytics_agent.contracts import AnalyticsResponse

    settings = Settings(
        _env_file=None,
        api_key=CHAT_KEY,
        checkpoint_path=tmp_path / "slow.sqlite",
        request_timeout=0.3,
        max_concurrent=1,
    )
    service = AnalyticsService(settings, agent=components([]))
    release = threading.Event()

    def slow(*args):
        release.wait(timeout=10)
        return AnalyticsResponse(answer="finished", status="insufficient_evidence")

    service.chat = slow
    with TestClient(create_app(settings, service)) as client:
        headers = {"X-API-Key": CHAT_KEY}
        try:
            response = client.post("/v1/chat", headers=headers, json={"question": "Count orders"})
            assert response.status_code == 504
            assert client.get("/ready").status_code == 200  # the only chat slot is still held
        finally:
            release.set()
        body = response.json()
        headers["X-Session-Token"] = body["session_token"]
        service.authorize(body["session_id"], body["session_token"])
