"""LiveKit pipeline metrics → our spans, so voice turns get STT / end-of-turn / TTS bars in the waterfall."""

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
