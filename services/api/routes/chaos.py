from fastapi import APIRouter, Depends, HTTPException, Request

from core.chaos import ChaosFlags
from core.orchestrator.run import Deps
from services.api import deps as d

router = APIRouter(tags=["demo"])


@router.get("/chaos")
async def chaos_enabled(request: Request) -> dict[str, bool]:
    return {"enabled": d.settings(request).demo_chaos}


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
