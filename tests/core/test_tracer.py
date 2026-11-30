import asyncio
import logging

import pytest

from core.tracing.redact import redact
from core.tracing.tracer import Span, Tracer


async def collect() -> tuple[list[Span], Tracer]:
    seen: list[Span] = []

    async def sink(s: Span) -> None:
        seen.append(s)

    return seen, Tracer(session_id="00000000-0000-0000-0000-000000000001", trace_id="turn-1", sinks=[sink])


async def test_nested_parent_ids() -> None:
    seen, t = await collect()
    async with t.span("turn", "turn") as root:
        async with t.span("tool", "verify_customer") as child:
            pass
    assert child.parent_id == root.id
    assert root.parent_id is None
    assert [s.name for s in seen] == ["verify_customer", "turn"]  # emitted on close, innermost first
    assert all(s.trace_id == "turn-1" for s in seen)


async def test_duration_recorded() -> None:
    seen, t = await collect()
    async with t.span("llm", "llm") as s:
        await asyncio.sleep(0.02)
        s.set(model="gpt-5.4-mini", ttft_ms=12)
    assert seen[0].duration_ms >= 15
    assert seen[0].attrs["model"] == "gpt-5.4-mini"


async def test_span_records_error_and_reraises() -> None:
    seen, t = await collect()
    with pytest.raises(ValueError):
        async with t.span("tool", "boom"):
            raise ValueError("bad")
    assert seen[0].attrs["error"] == "ValueError: bad"


async def test_record_external_span() -> None:
    seen, t = await collect()
    await t.record_external("eou", "end_of_utterance", duration_ms=310.0, attrs={"transcription_delay": 0.1})
    assert seen[0].kind == "eou" and seen[0].duration_ms == 310.0


def test_redact_email_and_pin() -> None:
    assert redact({"email": "pro.priya@example.com", "pin": "2222"}) == {"email": "p***@example.com"}


def test_redact_nested_and_free_text() -> None:
    out = redact({"messages": [{"content": "I'm pro.priya@example.com and my pin is 2222"}]})
    text = out["messages"][0]["content"]
    assert "pro.priya@" not in text and "2222" not in text
    assert "p***@example.com" in text


async def test_sink_failure_does_not_raise(caplog: pytest.LogCaptureFixture) -> None:
    async def bad(_: Span) -> None:
        raise RuntimeError("sink down")

    seen, t = await collect()
    t.sinks.insert(0, bad)
    with caplog.at_level(logging.WARNING):
        async with t.span("tool", "ok"):
            pass
    assert len(seen) == 1  # other sinks still receive the span
    assert "sink down" in caplog.text


async def test_spans_are_redacted_before_sinks() -> None:
    seen, t = await collect()
    async with t.span("tool", "verify_customer", args={"email": "a.b@example.com", "pin": "1234"}):
        pass
    assert seen[0].attrs["args"] == {"email": "a***@example.com"}


async def test_queue_sink_receives_span() -> None:
    from core.tracing.tracer import queue_sink

    q: asyncio.Queue[Span] = asyncio.Queue()
    t = Tracer(session_id="00000000-0000-0000-0000-000000000001", trace_id="t", sinks=[queue_sink(q)])
    async with t.span("guard", "G1"):
        pass
    assert (await q.get()).name == "G1"


async def test_db_sink_writes_redacted_span(pool) -> None:  # type: ignore[no-untyped-def]
    from core.tracing.tracer import db_sink, drain_writes

    sid = str(await pool.fetchval("INSERT INTO sessions DEFAULT VALUES RETURNING id"))
    t = Tracer(session_id=sid, trace_id="turn-9", sinks=[db_sink(pool)])
    async with t.span("tool", "verify_customer", args={"email": "a.b@example.com", "pin": "1234"}):
        pass
    await drain_writes()  # written in the background, off the turn's critical path
    row = await pool.fetchrow("SELECT kind, name, attrs FROM spans WHERE trace_id = 'turn-9'")
    assert (row["kind"], row["name"]) == ("tool", "verify_customer")
    assert row["attrs"]["args"] == {"email": "a***@example.com"}
