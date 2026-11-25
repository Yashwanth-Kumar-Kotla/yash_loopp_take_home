"""POST /chat → Server-Sent Events. Each AgentEvent becomes one SSE frame: `event: <type>`, `data: <json>`."""

import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
from sse_starlette.sse import EventSourceResponse

from core.memory.store import SessionBusy
from core.orchestrator.run import Deps, Mode, TurnContext, run_turn
from services.api import deps as d

log = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])
MAX_TEXT = 2000


class ChatRequest(BaseModel):
    session_id: uuid.UUID
    turn_id: uuid.UUID = Field(
        description="Client-generated; re-sending the same id replays the stored outcome"
    )
    text: str

    @field_validator("text")
    @classmethod
    def _text(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("text is empty")
        if len(v) > MAX_TEXT:
            raise ValueError(f"text is longer than {MAX_TEXT} characters")
        return v


def _frame(event: str, data: dict[str, Any]) -> dict[str, str]:
    return {"event": event, "data": json.dumps(data, default=str)}


async def chat_events(
    deps: Deps, session_id: str, turn_id: str, text: str, mode: Mode
) -> AsyncIterator[dict[str, str]]:
    """One turn as SSE frames. A turn_id seen before is replayed from the turns table, never re-run."""
    record = await deps.store.begin_turn(turn_id, session_id)
    if record is not None:
        outcome = record.outcome or {}
        yield _frame(
            "turn_end",
            {
                "turn_id": turn_id,
                "text": outcome.get("text", ""),
                "replayed": True,
                "status": record.status,
                "usage": None,
                "cost_usd": 0.0,
                "latency_ms": 0,
                "ttft_ms": None,
            },
        )
        return
    ctx = TurnContext(session_id=session_id, turn_id=turn_id, mode=mode, preemptive=False, deps=deps)
    try:
        async for event in run_turn(ctx, text):
            data = event.model_dump(mode="json")
            if event.type == "turn_end":
                data["replayed"] = False
            yield _frame(event.type, data)
    except Exception:  # last line of defence: never leave the browser hanging without a terminal event
        log.exception("turn %s crashed", turn_id)
        yield _frame(
            "error",
            {
                "kind": "upstream",
                "retryable": True,
                "user_message": "Something went wrong on my side. Please try again.",
            },
        )
        await deps.store.finish_turn(turn_id, {"text": ""}, status="failed")


async def _release_after(
    stack: AsyncExitStack, frames: AsyncIterator[dict[str, str]]
) -> AsyncIterator[dict[str, str]]:
    try:
        async for f in frames:
            yield f
    finally:
        await stack.aclose()


@router.post("/chat")
async def chat(req: ChatRequest, request: Request, deps: Deps = Depends(d.deps)) -> EventSourceResponse:
    sid, tid = str(req.session_id), str(req.turn_id)
    await d.require_session(deps, sid)
    lim = d.limits(request)
    d.enforce(lim.chat_ip, d.client_ip(request))
    d.enforce(lim.chat_session, sid)
    stack = AsyncExitStack()
    try:
        await stack.enter_async_context(deps.store.turn_lock(sid))
    except SessionBusy:
        await stack.aclose()
        raise HTTPException(
            409, {"code": "session_busy", "message": "This conversation is active in another tab."}
        ) from None
    return EventSourceResponse(
        _release_after(stack, chat_events(deps, sid, tid, req.text, "text")),
        ping=15,
        headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
    )
