import asyncio
import uuid

import asyncpg
import pytest

from core.chaos import ChaosFlags
from core.memory.store import MemoryStore, SessionBusy, StoredMessage
from core.tools.schemas import SessionFacts


def user(text: str, mode: str = "text") -> StoredMessage:
    return StoredMessage(role="user", mode=mode, content=text)  # type: ignore[arg-type]


async def test_roundtrip_messages_and_facts(pool: asyncpg.Pool) -> None:
    store = MemoryStore(pool)
    sid = await store.create_session()
    turn = str(uuid.uuid4())
    await store.append(sid, turn, user("hi"))
    await store.append(sid, turn, StoredMessage(role="assistant", mode="text", content="Hello!"))
    await store.save_facts(sid, SessionFacts(verified_customer_id="CUS-002", tier="pro"))
    ctx = await store.load(sid)
    assert [m.content for m in ctx.messages] == ["hi", "Hello!"]
    assert ctx.facts.verified_customer_id == "CUS-002" and ctx.facts.tier == "pro"
    assert ctx.chaos == ChaosFlags()


async def test_window_is_last_12(pool: asyncpg.Pool) -> None:
    store = MemoryStore(pool)
    sid = await store.create_session()
    for i in range(20):
        await store.append(sid, str(uuid.uuid4()), user(f"m{i}"))
    ctx = await store.load(sid)
    assert [m.content for m in ctx.messages] == [f"m{i}" for i in range(8, 20)]


async def test_window_never_starts_with_orphan_tool_message(pool: asyncpg.Pool) -> None:
    store = MemoryStore(pool)
    sid = await store.create_session()
    t = str(uuid.uuid4())
    await store.append(sid, t, user("verify me"))
    for i in range(6):
        await store.append(
            sid,
            t,
            StoredMessage(
                role="assistant",
                mode="text",
                tool_name="search_policies",
                tool_call_id=f"call_{i}",
                tool_args={"query": "x"},
            ),
        )
        await store.append(
            sid,
            t,
            StoredMessage(
                role="tool",
                mode="text",
                tool_name="search_policies",
                tool_call_id=f"call_{i}",
                tool_result={"ok": True},
            ),
        )
    await store.append(sid, t, StoredMessage(role="assistant", mode="text", content="done"))
    ctx = await store.load(sid)
    assert ctx.messages and ctx.messages[0].role != "tool"
    assert ctx.messages[-1].content == "done"
    oa = [m.to_openai() for m in ctx.messages]
    ids_called = {c["id"] for m in oa if m.get("tool_calls") for c in m["tool_calls"]}
    assert all(m["tool_call_id"] in ids_called for m in oa if m["role"] == "tool")


async def test_to_openai_shapes() -> None:
    call = StoredMessage(
        role="assistant",
        mode="text",
        tool_name="verify_customer",
        tool_call_id="call_1",
        tool_args={"email": "a@b.co", "pin": "1111"},
    )
    res = StoredMessage(
        role="tool", mode="text", tool_name="verify_customer", tool_call_id="call_1", tool_result={"ok": True}
    )
    a = call.to_openai()
    assert a["tool_calls"][0]["function"]["name"] == "verify_customer"
    assert res.to_openai() == {"role": "tool", "tool_call_id": "call_1", "content": '{"ok": true}'}
    cut = StoredMessage(
        role="assistant", mode="voice", content="Your refund is", interrupted=True
    ).to_openai()
    assert cut["content"].endswith("[interrupted by the customer]")


async def test_lock_busy_raises(pool: asyncpg.Pool) -> None:
    store = MemoryStore(pool)
    sid = await store.create_session()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def holder() -> None:
        async with store.turn_lock(sid):
            entered.set()
            await release.wait()

    task = asyncio.create_task(holder())
    await entered.wait()
    with pytest.raises(SessionBusy):
        async with store.turn_lock(sid):
            pass
    release.set()
    await task
    async with store.turn_lock(sid):  # free again after release
        pass


async def test_begin_turn_idempotent(pool: asyncpg.Pool) -> None:
    store = MemoryStore(pool)
    sid = await store.create_session()
    tid = str(uuid.uuid4())
    assert await store.begin_turn(tid, sid) is None
    await store.finish_turn(tid, {"text": "Refund issued"})
    rec = await store.begin_turn(tid, sid)
    assert rec is not None and rec.status == "done" and rec.outcome == {"text": "Refund issued"}


async def test_mode_switch_preserves_facts(pool: asyncpg.Pool) -> None:
    store = MemoryStore(pool)
    sid = await store.create_session()
    facts = SessionFacts(
        verified_customer_id="CUS-002",
        tier="pro",
        contract_status="active",
        policy_chunk_ids_seen=["refunds#1"],
    )
    await store.append(sid, str(uuid.uuid4()), user("I'm Priya", mode="text"))
    await store.save_facts(sid, facts)
    await store.set_mode(sid, "voice")
    ctx = await store.load(sid)
    assert ctx.facts == facts
    assert ctx.messages[0].mode == "text"


async def test_save_chaos_roundtrip_and_facts_untouched(pool: asyncpg.Pool) -> None:
    store = MemoryStore(pool)
    sid = await store.create_session()
    await store.save_facts(sid, SessionFacts(tier="pro"))
    await store.save_chaos(sid, ChaosFlags(fail_next_tool=True))
    ctx = await store.load(sid)
    assert ctx.chaos.fail_next_tool and ctx.facts.tier == "pro"


async def test_load_unknown_session_raises(pool: asyncpg.Pool) -> None:
    from core.memory.store import SessionNotFound

    with pytest.raises(SessionNotFound):
        await MemoryStore(pool).load(str(uuid.uuid4()))


class FakeSummarizer:
    def __init__(self) -> None:
        self.calls = 0

    async def summarize(self, previous: str, transcript: str) -> str:
        self.calls += 1
        return f"summary#{self.calls} of {transcript.count(chr(10)) + 1} lines"


async def test_maybe_summarize_folds_older_messages(pool: asyncpg.Pool) -> None:
    store = MemoryStore(pool)
    sid = await store.create_session()
    for i in range(15):
        await store.append(sid, str(uuid.uuid4()), user(f"m{i}"))
    fake = FakeSummarizer()
    await store.maybe_summarize(sid, fake)
    ctx = await store.load(sid)
    assert ctx.summary == "summary#1 of 3 lines"  # m0..m2 fall outside the 12-message window
    await store.maybe_summarize(sid, fake)
    assert fake.calls == 1  # nothing new to fold
