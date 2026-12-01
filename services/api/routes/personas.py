"""The demo customers shown in the header menu, with their PINs (demo data only)."""

from typing import Any

from fastapi import APIRouter, Depends

from core.orchestrator.run import Deps
from services.api import deps as d

router = APIRouter(tags=["demo"])


@router.get("/personas")
async def personas(deps: Deps = Depends(d.deps)) -> list[dict[str, Any]]:
    """Demo-only: the seeded customers and their support PINs, so reviewers can try every path."""
    rows = await deps.pool.fetch(
        "SELECT email, name, tier::text, contract_status::text, verification_pin FROM customers ORDER BY id"
    )
    return [
        {
            "email": r["email"],
            "name": r["name"],
            "tier": r["tier"],
            "contract_status": r["contract_status"],
            "pin": r["verification_pin"],
        }
        for r in rows
    ]
