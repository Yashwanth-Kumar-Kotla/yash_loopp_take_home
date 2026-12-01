"""Helpers the routes share: dependencies, settings, rate limits and session checks."""

from fastapi import HTTPException, Request

from core.config.settings import Settings
from core.orchestrator.run import Deps
from services.api.ratelimit import Limits, TokenBucket


def deps(request: Request) -> Deps:
    d: Deps | None = request.app.state.deps
    if d is None:
        raise HTTPException(503, {"code": "starting_up"})
    return d


def settings(request: Request) -> Settings:
    s: Settings = request.app.state.settings
    return s


def limits(request: Request) -> Limits:
    lim: Limits = request.app.state.limits
    return lim


def client_ip(request: Request) -> str:
    # uvicorn --proxy-headers already resolves X-Forwarded-For from Railway's proxy into request.client
    return request.client.host if request.client else "unknown"


def enforce(bucket: TokenBucket, key: str) -> None:
    wait = bucket.take(key)
    if wait is not None:
        seconds = max(1, int(wait + 0.999))
        raise HTTPException(
            429, {"code": "rate_limited", "retry_after": seconds}, headers={"Retry-After": str(seconds)}
        )


async def require_session(d: Deps, session_id: str) -> None:
    if not await d.store.exists(session_id):
        raise HTTPException(404, {"code": "session_not_found"})
