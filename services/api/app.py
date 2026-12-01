"""The FastAPI app: routes, CORS, and the dependency graph built once per process."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from core.config.settings import VERSION, Settings, get_settings
from core.orchestrator.background import drain_background
from core.orchestrator.run import Deps
from services.api.ratelimit import Limits
from services.api.routes import chaos, chat, personas, sessions, traces, voice

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(deps: Deps | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned = app.state.deps is None
        if owned:
            from services.api.runtime import build_deps

            app.state.deps = await build_deps(settings)
        yield
        await drain_background()
        if owned:
            await app.state.deps.pool.close()

    app = FastAPI(title="Loopp Support Agent API", version=VERSION, lifespan=lifespan)
    app.state.deps = deps
    app.state.settings = settings
    app.state.limits = Limits()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
        expose_headers=["Retry-After"],
    )
    for r in (sessions.router, chat.router, traces.router, personas.router, chaos.router, voice.router):
        app.include_router(r)

    @app.get("/healthz")
    async def healthz() -> dict[str, object]:
        return {"ok": True, "version": VERSION}

    return app


app = create_app()
