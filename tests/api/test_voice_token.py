import json

import asyncpg
import pytest
from httpx import ASGITransport, AsyncClient
from livekit import api

from core.config.settings import Settings
from services.api.app import create_app
from tests.core.test_orchestrator import FakeLLM, make_deps

SECRET = "test-secret-that-is-long-enough-for-hs256-signing"
LK = dict(livekit_url="wss://example.livekit.cloud", livekit_api_key="APItest", livekit_api_secret=SECRET)


async def _app(pool: asyncpg.Pool) -> tuple[object, str]:
    deps = make_deps(pool, FakeLLM([]))
    return create_app(deps=deps, settings=Settings(**LK)), await deps.store.create_session()


async def test_voice_token_grants_room_and_dispatches_agent(pool: asyncpg.Pool) -> None:
    app, sid = await _app(pool)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:  # type: ignore[arg-type]
        resp = await client.post("/voice/token", json={"session_id": sid})
    assert resp.status_code == 200
    body = resp.json()
    assert body["room"] == f"sess_{sid}" and body["url"] == "wss://example.livekit.cloud"
    claims = api.TokenVerifier("APItest", SECRET).verify(body["token"])
    assert claims.video is not None and claims.video.room == f"sess_{sid}"
    assert claims.video.room_join and claims.video.can_publish and claims.video.can_subscribe
    assert claims.room_config is not None
    agents = list(claims.room_config.agents)
    assert agents[0].agent_name == Settings(**LK).voice_agent_name  # "support-agent" unless set per machine
    assert json.loads(agents[0].metadata) == {"session_id": sid}


async def test_voice_token_rejects_non_uuid(pool: asyncpg.Pool) -> None:
    app, _ = await _app(pool)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:  # type: ignore[arg-type]
        resp = await client.post("/voice/token", json={"session_id": "not-a-uuid"})
    assert resp.status_code == 422


@pytest.mark.parametrize("missing", ["livekit_url", "livekit_api_key"])
async def test_voice_token_503_when_not_configured(pool: asyncpg.Pool, missing: str) -> None:
    deps = make_deps(pool, FakeLLM([]))
    app = create_app(deps=deps, settings=Settings(**{**LK, missing: ""}))
    sid = await deps.store.create_session()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        resp = await client.post("/voice/token", json={"session_id": sid})
    assert resp.status_code == 503
