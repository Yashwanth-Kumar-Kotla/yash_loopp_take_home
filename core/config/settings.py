"""Settings from the environment (.env locally, service variables in production)."""

from functools import lru_cache
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

VERSION = "0.1.0"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://postgres:postgres@localhost:5432/support"
    openai_api_key: str = ""
    llm_model: str = "gpt-5.4-mini"
    llm_fallback_model: str = "gpt-4.1-mini"
    classifier_model: str = "gpt-4.1-mini"
    embed_model: str = "text-embedding-3-small"

    deepgram_api_key: str = ""
    cartesia_api_key: str = ""
    livekit_url: str = ""
    livekit_api_key: str = ""
    livekit_api_secret: str = ""
    # Name the voice worker registers under. A local worker uses its own name so LiveKit never sends a local
    # call to the production worker (which can't see the local database), or the reverse.
    voice_agent_name: str = "support-agent"

    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["http://localhost:3000"])
    demo_chaos: bool = False
    tau_lo: float = 0.40
    tau_hi: float = 0.70

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, v: object) -> object:
        if isinstance(v, str):
            return [o.strip() for o in v.split(",") if o.strip()]
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
