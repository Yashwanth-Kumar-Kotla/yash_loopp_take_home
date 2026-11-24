from pathlib import Path

import yaml
from pydantic import BaseModel


class ModelPrice(BaseModel, frozen=True):
    input_per_1m: float
    cached_input_per_1m: float
    output_per_1m: float


class Pricing(BaseModel, frozen=True):
    last_verified: str
    models: dict[str, ModelPrice]
    embed_per_1m: float
    stt_per_minute: float
    tts_per_1k_chars: float


class Usage(BaseModel):
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0  # subset of input_tokens served from the prompt cache
    stt_seconds: float = 0.0
    tts_chars: int = 0
    embed_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            model=self.model or other.model,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            stt_seconds=self.stt_seconds + other.stt_seconds,
            tts_chars=self.tts_chars + other.tts_chars,
            embed_tokens=self.embed_tokens + other.embed_tokens,
        )


def load_pricing(path: Path | str) -> Pricing:
    with open(path) as f:
        return Pricing.model_validate(yaml.safe_load(f))


def cost_usd(usage: Usage, pricing: Pricing) -> float:
    total = 0.0
    m = pricing.models.get(usage.model)
    if m is not None:
        uncached = max(usage.input_tokens - usage.cached_tokens, 0)
        total += uncached / 1e6 * m.input_per_1m
        total += usage.cached_tokens / 1e6 * m.cached_input_per_1m
        total += usage.output_tokens / 1e6 * m.output_per_1m
    total += usage.embed_tokens / 1e6 * pricing.embed_per_1m
    total += usage.stt_seconds / 60 * pricing.stt_per_minute
    total += usage.tts_chars / 1000 * pricing.tts_per_1k_chars
    return total
