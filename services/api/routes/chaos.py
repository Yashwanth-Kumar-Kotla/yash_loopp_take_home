"""Demo-only failure injection (fail the next tool, a model timeout, a 429) and a demo data reset.
Both are off unless DEMO_CHAOS is set."""

from fastapi import APIRouter, Depends, HTTPException, Request

from core.chaos import ChaosFlags
from core.orchestrator.run import Deps
from services.api import deps as d

router = APIRouter(tags=["demo"])


@router.get("/chaos")
async def chaos_enabled(request: Request) -> dict[str, bool]:
    return {"enabled": d.settings(request).demo_chaos}


@router.get("/chaos/{session_id}")
async def get_chaos(session_id: str, request: Request, deps: Deps = Depends(d.deps)) -> ChaosFlags:
    """What is still armed for this session. Each flag clears once it fires, so the UI can show whether a
    fault is still waiting or has already happened."""
    if not d.settings(request).demo_chaos:
        raise HTTPException(404)
    await d.require_session(deps, session_id)
    return (await deps.store.load(session_id)).chaos


@router.post("/chaos/{session_id}")
async def set_chaos(
    session_id: str, flags: ChaosFlags, request: Request, deps: Deps = Depends(d.deps)
) -> ChaosFlags:
    """Demo-only failure injection (fail next tool / model timeout / 429). Each flag fires once."""
    if not d.settings(request).demo_chaos:
        raise HTTPException(404)
    await d.require_session(deps, session_id)
    current = (await deps.store.load(session_id)).chaos
    merged = ChaosFlags(**{k: getattr(current, k) or getattr(flags, k) for k in ChaosFlags.model_fields})
    await deps.store.save_chaos(session_id, merged)
    return merged


@router.post("/demo/reset")
async def demo_reset(request: Request, deps: Deps = Depends(d.deps)) -> dict[str, bool]:
    """Demo-only: undo refunds, tickets and account edits so the Loom scenarios can be replayed."""
    if not d.settings(request).demo_chaos:
        raise HTTPException(404)
    async with deps.pool.acquire() as conn, conn.transaction():
        await conn.execute("DELETE FROM refunds")
        await conn.execute("DELETE FROM tickets")
        await conn.execute("ALTER SEQUENCE ticket_seq RESTART WITH 1042")
        await conn.execute("UPDATE sessions SET escalated = false")
    return {"ok": True}
