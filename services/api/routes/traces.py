"""GET /traces/{session_id}: stored spans, then (follow=true) new ones as they land.
Polling the spans table makes this work for BOTH processes: chat turns (api) and voice turns (voice-agent)."""

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC

from fastapi import APIRouter, Depends
from sse_starlette.sse import EventSourceResponse

from core.orchestrator.run import Deps
from services.api import deps as d

router = APIRouter(tags=["observability"])
POLL_S = 0.5


async def _spans(deps: Deps, session_id: str, follow: bool) -> AsyncIterator[dict[str, str]]:
    last = 0
    while True:
        rows = await deps.pool.fetch(
            """SELECT seq, id, trace_id, session_id::text, parent_id, kind, name, started_at, duration_ms,
                      attrs FROM spans WHERE session_id = $1::uuid AND seq > $2 ORDER BY seq LIMIT 500""",
            session_id,
            last,
        )
        for r in rows:
            last = r["seq"]
            span = {k: v for k, v in dict(r).items() if k != "seq"}
            # ISO 8601 with milliseconds: what browsers parse reliably (str(datetime) has a space + µs)
            span["started_at"] = r["started_at"].astimezone(UTC).isoformat(timespec="milliseconds")
            yield {"event": "span", "data": json.dumps({"span": span}, default=str)}
        if not follow and len(rows) < 500:
            return
        if len(rows) < 500:
            await asyncio.sleep(POLL_S)


@router.get("/traces/{session_id}")
async def traces(session_id: str, follow: bool = True, deps: Deps = Depends(d.deps)) -> EventSourceResponse:
    await d.require_session(deps, session_id)
    return EventSourceResponse(_spans(deps, session_id, follow), ping=15)
