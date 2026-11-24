import json
import uuid

import pytest
from httpx import ASGITransport, AsyncClient
from livekit import api

from core.config.settings import get_settings

SECRET = "test-secret-that-is-long-enough-for-hs256-signing"


@pytest.fixture
def lk_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVEKIT_URL", "wss://example.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", "APItest")
    monkeypatch.setenv("LIVEKIT_API_SECRET", SECRET)
    get_settings.cache_clear()


async def test_voice_token_grants_room_and_dispatches_agent(lk_env: None) -> None:
    from services.api.app import create_app

    sid = str(uuid.uuid4())
    async with AsyncClient(transport=ASGITransport(app=create_app()), base_url="http://t") as client:
        resp = await client.post("/voice/token", json={"session_id": sid})
    assert resp.status_code == 200
    body = resp.json()
    assert body["room"] == f"sess_{sid}"
    assert body["url"] == "wss://example.livekit.cloud"

    claims = api.TokenVerifier("APItest", SECRET).verify(body["token"])
    assert claims.video is not None
    assert claims.video.room == f"sess_{sid}"
    assert claims.video.room_join and claims.video.can_publish and claims.video.can_subscribe
    assert claims.room_config is not None
    agents = list(claims.room_config.agents)
    assert agents[0].agent_name == "support-agent"
    assert json.loads(agents[0].metadata) == {"session_id": sid}


async def test_voice_token_rejects_non_uuid(lk_env: None) -> None:
    from services.api.app import create_app

    async with AsyncClient(transport=ASGITransport(app=create_app()), base_url="http://t") as client:
        resp = await client.post("/voice/token", json={"session_id": "not-a-uuid"})
    assert resp.status_code == 422
