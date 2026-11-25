"""The one event stream both modes consume: SSE frames in chat, data-channel messages + TTS text in voice."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from core.pricing import Usage
from core.tracing.tracer import Span


class StatusEvent(BaseModel):
    type: Literal["status"] = "status"
    label: str


class ToolStartEvent(BaseModel):
    type: Literal["tool_start"] = "tool_start"
    name: str
    label: str
    args: dict[str, object] = Field(default_factory=dict)  # redacted


class ToolEndEvent(BaseModel):
    type: Literal["tool_end"] = "tool_end"
    name: str
    ok: bool
    duration_ms: int
    summary: str = ""
    error_code: str | None = None


class GuardEvent(BaseModel):
    type: Literal["guard"] = "guard"
    layer: Literal["G1", "G2", "G3", "G4", "G5"]
    decision: str
    score: float | None = None
    detail: str | None = None


class TokenEvent(BaseModel):
    type: Literal["token"] = "token"
    text: str


class CitationEvent(BaseModel):
    type: Literal["citation"] = "citation"
    chunk_ids: list[str]
    tags: list[str] = []  # the [cN] tag used in the answer text, parallel to chunk_ids


class EscalatedEvent(BaseModel):
    type: Literal["escalated"] = "escalated"
    ticket_id: str
    reason_code: str


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    kind: Literal["timeout", "rate_limited", "upstream", "tool_failure", "budget"]
    retryable: bool
    user_message: str
    retry_after: float | None = None


class SpanEvent(BaseModel):
    type: Literal["span"] = "span"
    span: Span


class TurnEndEvent(BaseModel):
    type: Literal["turn_end"] = "turn_end"
    turn_id: str
    text: str
    usage: Usage
    cost_usd: float
    latency_ms: int
    ttft_ms: int | None


AgentEvent = Annotated[
    StatusEvent
    | ToolStartEvent
    | ToolEndEvent
    | GuardEvent
    | TokenEvent
    | CitationEvent
    | EscalatedEvent
    | ErrorEvent
    | SpanEvent
    | TurnEndEvent,
    Field(discriminator="type"),
]
