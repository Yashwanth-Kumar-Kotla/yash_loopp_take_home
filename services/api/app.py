from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from core.config.settings import VERSION, get_settings
from services.api.routes import voice


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="Loopp Support Agent API", version=VERSION)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Retry-After"],
    )

    app.include_router(voice.router)

    @app.get("/healthz")
    async def healthz() -> dict[str, object]:
        return {"ok": True, "version": VERSION}

    return app


app = create_app()
