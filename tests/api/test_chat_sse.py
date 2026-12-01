import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import asyncpg
import pytest
from httpx import ASGITransport, AsyncClient

from core.config.settings import Settings
from core.orchestrator.events import StatusEvent, TokenEvent, TurnEndEvent
from core.pricing import Usage
from services.api import routes
from services.api.app import create_app
from tests.core.test_orchestrator import VERIFY, FakeLLM, make_deps


def frames(body: str) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for block in body.replace("\r\n", "\n").split("\n\n"):
        ev = data = None
        for line in block.split("\n"):
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:].strip())
        if ev and data is not None:
            out.append((ev, data))
    return out


def client(app: Any) -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app, client=("10.0.0.1", 1234)), base_url="http://t")


async def new_app(pool: asyncpg.Pool, llm: FakeLLM | None = None, **settings: Any) -> tuple[Any, str]:
    from core.tracing.tracer import db_sink

    deps = make_deps(pool, llm or FakeLLM(["Hello there!"]))
    deps.tracer_sinks = [db_sink(pool)]
    app = create_app(deps=deps, settings=Settings(**settings))
    sid = await deps.store.create_session()
    return app, sid


def body(sid: str, text: str = "How do refunds work?", turn_id: str | None = None) -> dict[str, str]:
    return {"session_id": sid, "turn_id": turn_id or str(uuid.uuid4()), "text": text}


async def fake_turn(ctx: Any, text: str) -> AsyncIterator[Any]:
    yield StatusEvent(label="Thinking…")
    yield TokenEvent(text="Hi!")
    yield TurnEndEvent(
        turn_id=ctx.turn_id, text="Hi!", usage=Usage(model="m"), cost_usd=0.0, latency_ms=5, ttft_ms=3
    )


# ---------------------------------------------------------------- sessions / personas


async def test_create_session(pool: asyncpg.Pool) -> None:
    app, _ = await new_app(pool)
    async with client(app) as c:
        r = await c.post("/sessions")
    assert r.status_code == 200
    uuid.UUID(r.json()["session_id"])


async def test_personas_lists_demo_customers(pool: asyncpg.Pool) -> None:
    app, _ = await new_app(pool)
    async with client(app) as c:
        r = await c.get("/personas")
    people = {p["email"]: p for p in r.json()}
    assert people["pro.priya@example.com"]["pin"] == "2222"
    assert people["pro.priya@example.com"]["tier"] == "pro"
    assert len(people) == 5


# ---------------------------------------------------------------- chat SSE


async def test_chat_streams_events_in_order(pool: asyncpg.Pool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(routes.chat, "run_turn", fake_turn)
    app, sid = await new_app(pool)
    async with client(app) as c:
        r = await c.post("/chat", json=body(sid))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert [e for e, _ in frames(r.text)] == ["status", "token", "turn_end"]


async def test_chat_real_turn_end_to_end(pool: asyncpg.Pool) -> None:
    app, sid = await new_app(pool, FakeLLM(["Refunds go back to your card [c1]."]))
    async with client(app) as c:
        r = await c.post("/chat", json=body(sid))
    events = [e for e, _ in frames(r.text)]
    assert events[-1] == "turn_end" and "token" in events and "guard" in events


async def test_empty_text_422(pool: asyncpg.Pool) -> None:
    app, sid = await new_app(pool)
    async with client(app) as c:
        assert (await c.post("/chat", json=body(sid, text="   "))).status_code == 422
        assert (await c.post("/chat", json=body(sid, text="x" * 2001))).status_code == 422


async def test_unknown_session_404(pool: asyncpg.Pool) -> None:
    app, _ = await new_app(pool)
    async with client(app) as c:
        r = await c.post("/chat", json=body(str(uuid.uuid4())))
    assert r.status_code == 404


async def test_rate_limit_11th_turn_429_with_retry_after(
    pool: asyncpg.Pool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(routes.chat, "run_turn", fake_turn)
    app, sid = await new_app(pool)
    async with client(app) as c:
        codes = [(await c.post("/chat", json=body(sid))).status_code for _ in range(10)]
        r = await c.post("/chat", json=body(sid))
    assert codes == [200] * 10
    assert r.status_code == 429
    assert 1 <= int(r.headers["retry-after"]) <= 60
    assert r.json()["detail"]["code"] == "rate_limited"


async def test_ip_rate_limit_across_sessions(pool: asyncpg.Pool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(routes.chat, "run_turn", fake_turn)
    app, _ = await new_app(pool)
    store = app.state.deps.store
    async with client(app) as c:
        codes = []
        for _ in range(31):  # 31 turns from one IP over many fresh sessions
            sid = await store.create_session()
            codes.append((await c.post("/chat", json=body(sid))).status_code)
    assert codes[:30] == [200] * 30 and codes[30] == 429


async def test_second_concurrent_turn_409(pool: asyncpg.Pool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two tabs on one session."""
    release = asyncio.Event()
    started = asyncio.Event()

    async def slow_turn(ctx: Any, text: str) -> AsyncIterator[Any]:
        started.set()
        await release.wait()
        async for e in fake_turn(ctx, text):
            yield e

    monkeypatch.setattr(routes.chat, "run_turn", slow_turn)
    app, sid = await new_app(pool)
    async with client(app) as c:
        first = asyncio.create_task(c.post("/chat", json=body(sid)))
        await asyncio.wait_for(started.wait(), 2)
        second = await c.post("/chat", json=body(sid))
        release.set()
        assert (await first).status_code == 200
    assert second.status_code == 409
    assert second.json()["detail"]["code"] == "session_busy"


async def test_disconnect_mid_turn_write_completes_and_replay(
    pool: asyncpg.Pool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The client vanishes right after the refund starts. The refund must still commit,
    and re-sending the same turn_id must return the stored outcome without running the turn again."""
    llm = FakeLLM(
        [
            VERIFY,
            ("search_policies", {"query": "refund"}),
            ("issue_refund", {"order_id": "ORD-1182", "amount": "79", "reason": "x"}),
            "Confirm?",
            "Done, refund issued.",
        ],
        intents=["in_scope", "affirm"],
    )
    app, sid = await new_app(pool, llm)
    async with client(app) as c:
        await c.post("/chat", json=body(sid, "pro.priya@example.com 2222 refund ORD-1182"))

    turn_id = str(uuid.uuid4())
    gen = routes.chat.chat_events(app.state.deps, sid, turn_id, "yes", "text")
    seen: list[str] = []
    async for frame in gen:
        seen.append(frame["event"])
        if frame["event"] == "tool_start":
            break  # the browser tab closed here
    await gen.aclose()
    for _ in range(50):  # the shielded refund keeps running in the background
        if await pool.fetchval("SELECT count(*) FROM refunds") == 1:
            break
        await asyncio.sleep(0.02)
    assert await pool.fetchval("SELECT count(*) FROM refunds") == 1

    calls_before = llm.calls
    async with client(app) as c:
        r = await c.post("/chat", json=body(sid, "yes", turn_id=turn_id))
    replay = frames(r.text)
    assert [e for e, _ in replay] == ["turn_end"]
    assert replay[0][1]["replayed"] is True
    assert llm.calls == calls_before
    assert await pool.fetchval("SELECT count(*) FROM refunds") == 1


async def test_replay_of_completed_turn_returns_stored_text(pool: asyncpg.Pool) -> None:
    app, sid = await new_app(pool, FakeLLM(["Refunds take 5-10 days [c1]."]))
    tid = str(uuid.uuid4())
    async with client(app) as c:
        await c.post("/chat", json=body(sid, turn_id=tid))
        r = await c.post("/chat", json=body(sid, turn_id=tid))
    [(ev, data)] = frames(r.text)
    assert ev == "turn_end" and data["text"] == "Refunds take 5-10 days [c1]." and data["replayed"] is True


# ---------------------------------------------------------------- traces, chaos, messages


async def test_traces_replay_stored_spans(pool: asyncpg.Pool) -> None:
    app, sid = await new_app(pool)
    async with client(app) as c:
        await c.post("/chat", json=body(sid))
        r = await c.get(f"/traces/{sid}?follow=false")
    kinds = {d["span"]["kind"] for e, d in frames(r.text) if e == "span"}
    assert {"turn", "guard", "llm"} <= kinds


async def test_chaos_404_when_disabled(pool: asyncpg.Pool) -> None:
    app, sid = await new_app(pool, demo_chaos=False)
    async with client(app) as c:
        r = await c.post(f"/chaos/{sid}", json={"fail_next_tool": True})
    assert r.status_code == 404


async def test_chaos_sets_flags_when_enabled(pool: asyncpg.Pool) -> None:
    app, sid = await new_app(pool, demo_chaos=True)
    async with client(app) as c:
        r = await c.post(f"/chaos/{sid}", json={"fail_next_tool": True})
        assert (await c.get("/chaos")).json() == {"enabled": True}
    assert r.status_code == 200
    ctx = await app.state.deps.store.load(sid)
    assert ctx.chaos.fail_next_tool is True


async def test_chaos_state_reports_what_is_still_armed(pool: asyncpg.Pool) -> None:
    """Review: "Chaos armed" stayed on after the fault fired. The UI now reads the server's flags."""
    app, sid = await new_app(pool, demo_chaos=True)
    async with client(app) as c:
        assert (await c.get(f"/chaos/{sid}")).json()["fail_next_tool"] is False
        await c.post(f"/chaos/{sid}", json={"fail_next_tool": True})
        assert (await c.get(f"/chaos/{sid}")).json()["fail_next_tool"] is True
        ctx = await app.state.deps.store.load(sid)
        ctx.chaos.consume("fail_next_tool")
        await app.state.deps.store.save_chaos(sid, ctx.chaos)
        assert (await c.get(f"/chaos/{sid}")).json()["fail_next_tool"] is False


async def test_messages_endpoint_lists_conversation(pool: asyncpg.Pool) -> None:
    app, sid = await new_app(pool, FakeLLM(["Hi! How can I help?"]))
    async with client(app) as c:
        await c.post("/chat", json=body(sid, "hello, refund question"))
        r = await c.get(f"/sessions/{sid}/messages")
    msgs = r.json()
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[0]["mode"] == "text"


async def test_voice_token_rate_limited(pool: asyncpg.Pool) -> None:
    app, sid = await new_app(
        pool,
        livekit_url="wss://example.livekit.cloud",
        livekit_api_key="APItest",
        livekit_api_secret="test-secret-that-is-long-enough-for-hs256-signing",
    )
    async with client(app) as c:
        codes = [(await c.post("/voice/token", json={"session_id": sid})).status_code for _ in range(4)]
        unknown = await c.post("/voice/token", json={"session_id": str(uuid.uuid4())})
    assert codes == [200, 200, 200, 429]
    assert unknown.status_code == 404


async def test_demo_reset_clears_refunds_and_tickets(pool: asyncpg.Pool) -> None:
    app, sid = await new_app(pool, demo_chaos=True)
    await pool.execute(
        "INSERT INTO refunds (order_id, amount_cents, reason, idempotency_key) "
        "VALUES ('ORD-1182', 7900, 'x', 'k')"
    )
    await pool.execute(
        "INSERT INTO tickets (session_id, priority, reason_code, summary) "
        "VALUES ($1::uuid, 'low', 'customer_request', 's')",
        sid,
    )
    async with client(app) as c:
        r = await c.post("/demo/reset")
    assert r.status_code == 200
    assert await pool.fetchval("SELECT count(*) FROM refunds") == 0
    assert await pool.fetchval("SELECT count(*) FROM tickets") == 0
    assert await pool.fetchval("SELECT count(*) FROM customers") == 5  # seed customers untouched


async def test_demo_reset_404_when_disabled(pool: asyncpg.Pool) -> None:
    app, _ = await new_app(pool, demo_chaos=False)
    async with client(app) as c:
        assert (await c.post("/demo/reset")).status_code == 404


async def test_trace_spans_use_iso_timestamps(pool: asyncpg.Pool) -> None:
    """Browsers can't reliably parse Python's str(datetime) ("2026-11-27 18:00:00.123456+00:00")."""
    import re

    app, sid = await new_app(pool)
    async with client(app) as c:
        await c.post("/chat", json=body(sid))
        r = await c.get(f"/traces/{sid}?follow=false")
    started = [d["span"]["started_at"] for e, d in frames(r.text) if e == "span"]
    assert started and all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}\+00:00", t) for t in started)
