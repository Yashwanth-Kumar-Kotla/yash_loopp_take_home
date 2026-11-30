"""Spans for the observability drawer (spec §9). One trace per turn (trace_id = turn_id).

    async with tracer.span("tool", "issue_refund", args=...) as s:
        ...
        s.set(ok=True)

Spans are redacted, then fanned out to sinks (DB writer, live SSE queue, LiveKit data channel).
A failing sink is logged and ignored: observability must never break a customer conversation.
"""

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import asyncpg
from pydantic import BaseModel, Field

from core.tracing.redact import redact

log = logging.getLogger(__name__)

SpanKind = Literal["turn", "stt", "eou", "llm", "tool", "retrieval", "guard", "tts"]


class Span(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    trace_id: str
    session_id: str
    parent_id: str | None = None
    kind: SpanKind
    name: str
    started_at: datetime
    duration_ms: float = 0.0
    attrs: dict[str, Any] = Field(default_factory=dict)

    def set(self, **attrs: Any) -> None:
        self.attrs.update(attrs)


SpanSink = Callable[[Span], Awaitable[None]]


class Tracer:
    def __init__(self, session_id: str, trace_id: str, sinks: list[SpanSink] | None = None) -> None:
        self.session_id = session_id
        self.trace_id = trace_id
        self.sinks: list[SpanSink] = sinks if sinks is not None else []
        # Parent tracking with a plain per-tracer stack, not a ContextVar: spans opened inside async
        # generators are closed during aclose() (voice barge-in), where ContextVar.reset() fails with
        # "token created in a different Context". One tracer = one turn, whose spans nest sequentially.
        self._stack: list[str] = []

    @asynccontextmanager
    async def span(self, kind: SpanKind, name: str, **attrs: Any) -> AsyncIterator[Span]:
        s = Span(
            trace_id=self.trace_id,
            session_id=self.session_id,
            parent_id=self._stack[-1] if self._stack else None,
            kind=kind,
            name=name,
            started_at=datetime.now(UTC),
            attrs=dict(attrs),
        )
        self._stack.append(s.id)
        t0 = time.perf_counter()
        try:
            yield s
        except BaseException as e:
            s.attrs["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            if s.id in self._stack:
                self._stack.remove(s.id)
            s.duration_ms = (time.perf_counter() - t0) * 1000
            await self.emit(s)

    async def record_external(
        self,
        kind: SpanKind,
        name: str,
        *,
        duration_ms: float,
        attrs: dict[str, Any] | None = None,
        ended_at: datetime | None = None,
    ) -> Span:
        """For spans timed elsewhere (LiveKit STT/EOU/TTS metrics)."""
        end = ended_at or datetime.now(UTC)
        s = Span(
            trace_id=self.trace_id,
            session_id=self.session_id,
            parent_id=self._stack[-1] if self._stack else None,
            kind=kind,
            name=name,
            started_at=end - timedelta(milliseconds=duration_ms),
            duration_ms=duration_ms,
            attrs=attrs or {},
        )
        await self.emit(s)
        return s

    async def emit(self, s: Span) -> None:
        s.attrs = redact(s.attrs)
        for sink in self.sinks:
            try:
                await sink(s)
            except Exception as e:  # noqa: BLE001 - observability must not break the conversation
                log.warning("span sink failed: %s", e)


# Span rows are written in the background: awaiting each INSERT put a DB round trip on the turn's critical
# path after every guard, model step and tool (voice traces). drain_writes() waits for them (tests, shutdown).
_WRITES: set[asyncio.Task[None]] = set()


async def drain_writes() -> None:
    while _WRITES:
        await asyncio.gather(*list(_WRITES), return_exceptions=True)


def db_sink(pool: asyncpg.Pool) -> SpanSink:
    async def write(s: Span) -> None:
        task = asyncio.ensure_future(_insert(s))
        _WRITES.add(task)
        task.add_done_callback(_WRITES.discard)

    async def _insert(s: Span) -> None:
        try:
            await _execute(s)
        except Exception as e:  # noqa: BLE001 - observability must not break the conversation
            log.warning("span write failed: %s", e)

    async def _execute(s: Span) -> None:
        await pool.execute(
            """INSERT INTO spans (id, trace_id, session_id, parent_id, kind, name, started_at,
                                  duration_ms, attrs)
               VALUES ($1, $2, $3::uuid, $4, $5, $6, $7, $8, $9) ON CONFLICT (id) DO NOTHING""",
            s.id,
            s.trace_id,
            s.session_id,
            s.parent_id,
            s.kind,
            s.name,
            s.started_at,
            s.duration_ms,
            s.model_dump(mode="json")["attrs"],
        )

    return write


def queue_sink(q: "asyncio.Queue[Span]") -> SpanSink:
    async def put(s: Span) -> None:
        q.put_nowait(s)

    return put
