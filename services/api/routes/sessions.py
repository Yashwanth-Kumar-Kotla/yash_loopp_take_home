"""Create a conversation, and list its messages (chat and voice share one history)."""

from typing import Any

from fastapi import APIRouter, Depends

from core.orchestrator.run import Deps
from services.api import deps as d

router = APIRouter(tags=["sessions"])


@router.post("/sessions")
async def create_session(deps: Deps = Depends(d.deps)) -> dict[str, str]:
    return {"session_id": await deps.store.create_session()}


@router.get("/sessions/{session_id}/messages")
async def messages(session_id: str, deps: Deps = Depends(d.deps)) -> list[dict[str, Any]]:
    """Conversation as the user saw it (both modes): user and assistant text, without tool plumbing."""
    await d.require_session(deps, session_id)
    return [
        {"role": m.role, "mode": m.mode, "content": m.content, "interrupted": m.interrupted}
        for m in await deps.store.all_messages(session_id)
        if m.role in ("user", "assistant") and not m.tool_name and m.content
    ]
