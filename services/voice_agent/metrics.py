"""LiveKit pipeline metrics → our spans, so voice turns get STT / end-of-turn / TTS bars in the waterfall."""

from datetime import datetime
from typing import Any

from livekit.agents.metrics import EOUMetrics, STTMetrics, TTSMetrics

from core.tracing.tracer import SpanKind

SpanSpec = tuple[SpanKind, str, float, dict[str, Any]]


def to_span(m: Any) -> SpanSpec | None:
    if isinstance(m, EOUMetrics):
        return (
            "eou",
            "end of turn",
            m.end_of_utterance_delay * 1000,
            {
                "transcription_delay_ms": round(m.transcription_delay * 1000),
                "end_of_utterance_delay_ms": round(m.end_of_utterance_delay * 1000),
            },
        )
    if isinstance(m, STTMetrics):
        return (
            "stt",
            "speech-to-text",
            m.audio_duration * 1000,
            {
                "audio_seconds": round(m.audio_duration, 3),
                "stt_seconds": m.audio_duration,
            },
        )
    if isinstance(m, TTSMetrics):
        return (
            "tts",
            "text-to-speech",
            m.duration * 1000,
            {
                "ttfb_ms": round(m.ttfb * 1000),
                "characters": m.characters_count,
                "audio_seconds": round(m.audio_duration, 3),
            },
        )
    return None


class PendingSpans:
    """End-of-turn metrics arrive BEFORE the reply (and its turn id) exists. Hold them, with their original
    end time, and file them under the turn that starts next."""

    def __init__(self) -> None:
        self._items: list[tuple[SpanSpec, datetime]] = []

    def add(self, spec: SpanSpec, *, ended_at: datetime) -> None:
        self._items.append((spec, ended_at))

    def drain(self) -> list[tuple[SpanSpec, datetime]]:
        items, self._items = self._items, []
        return items
