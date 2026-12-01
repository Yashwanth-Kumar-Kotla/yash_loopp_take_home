"""LiveKit voice worker. LiveKit owns the audio pipeline (VAD, end of turn, STT, TTS, barge-in); every reply
comes from OUR orchestrator through `SupportAgent.llm_node`. Chat and voice share one brain, one memory, one
trace store.

    python -m services.voice_agent.worker dev     # local, hot reload
    python -m services.voice_agent.worker start   # production
"""

import asyncio
import contextlib
import importlib
import json
import logging
import os
import uuid
from collections.abc import AsyncIterable
from contextlib import aclosing
from datetime import UTC, datetime
from typing import Any

from livekit import agents
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    ModelSettings,
    TurnHandlingOptions,
    llm,
)
from livekit.plugins import cartesia, deepgram, silero
from livekit.plugins import openai as lk_openai
from livekit.plugins.turn_detector.multilingual import MultilingualModel

from core.config.settings import get_settings
from core.memory.store import SessionBusy
from core.orchestrator.background import drain_background
from core.orchestrator.rules import small_talk
from core.orchestrator.run import Deps, TurnContext, run_turn
from core.pricing import Usage, cost_usd
from core.tracing.tracer import Tracer, db_sink
from services.voice_agent.bridge import customer_turn, events_to_speech, record_interruption
from services.voice_agent.metrics import PendingSpans, to_span

log = logging.getLogger("voice")
AGENT_NAME = get_settings().voice_agent_name
EVENTS_TOPIC = "agent-events"
MAX_SESSION_S = 600  # 10 voice minutes per session: a cost guard that a thorough test call doesn't hit
AWAY_HANGUP_S = 45  # after the 15 s "away" nudge → 60 s of silence in total

# Speech-to-text heard "pro dot Priya" as "pro dot pia", so the demo names and email dictation are hinted.
STT_KEYTERMS = [
    "Nimbus",
    "Nimbus Workspace",
    "example.com",
    "PIN",
    "ORD",
    "refund",
    "SSO",
    "Okta",
    "pro dot priya",
    "Priya",
    "ent dot eli",
    "Eli",
    "Omar",
    "dot",
    "at example dot com",
]

GREETING = "Hi, this is Nimbus support. How can I help you today?"
WELCOME_BACK = "I'm here, picking up where we left off. What can I do for you?"
NUDGE = "Are you still there? I can help with billing, refunds, or account questions."
GOODBYE_IDLE = "I'll end the call for now. You can switch back to voice or keep chatting anytime."
GOODBYE_LIMIT = "We've reached the voice time limit for this session. Let's continue in chat."

_deps: Deps | None = None


async def get_deps() -> Deps:
    """One dependency graph (DB pool, model clients) per worker process, reused across calls."""
    global _deps
    if _deps is None:
        from services.api.runtime import build_deps

        _deps = await build_deps(get_settings())
    return _deps


# Imported on first use, these froze the agent loop for 0.1-0.6 s each while the greeting played.
# Loading them in the warm process keeps that work off the call.
_PRELOAD = (
    "openai.resources.embeddings",
    "openai.lib.streaming.chat",
    "openai.lib._parsing._embeddings",
    "anyio._core._sockets",
    "filelock",
    "filelock._soft._exclusive",
    "aiohttp.cookiejar",
    "urllib3.util.retry",
)


def prewarm(proc: JobProcess) -> None:
    for name in _PRELOAD:
        with contextlib.suppress(ImportError):
            importlib.import_module(name)
    proc.userdata["vad"] = silero.VAD.load(
        activation_threshold=0.5, min_speech_duration=0.1, min_silence_duration=0.35
    )


# One pre-warmed process: the first call has no cold start, without the default 10 processes' RAM. Measured:
# main ~150 MB + turn-detector inference process ~580 MB + ~250 MB per job process, so the worker needs a
# 2 GB container. VOICE_IDLE_PROCESSES raises the warm pool on bigger machines.
server = AgentServer(setup_fnc=prewarm, num_idle_processes=int(os.environ.get("VOICE_IDLE_PROCESSES", "1")))


class SupportAgent(Agent):
    def __init__(self, deps: Deps, session_id: str, publish: Any, on_turn_start: Any = None) -> None:
        # Instructions are unused: our orchestrator builds its own prompts. LiveKit requires the field.
        super().__init__(instructions="Nimbus support agent (replies come from the orchestrator).")
        self.deps, self.session_id, self.publish = deps, session_id, publish
        self.current_turn_id: str | None = None
        # The customer said goodbye ("thanks, bye", "that's all"): hang up once the reply has been spoken,
        # instead of staying on the line and nudging "Are you still there?" 15 s later.
        self.said_goodbye = False
        self.on_turn_start = on_turn_start
        # (turn id, ms until the first words went to speech, filler?), kept until text-to-speech reports
        # its first byte
        self.first_audio: tuple[str, float, bool] | None = None

    async def llm_node(
        self, chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
    ) -> AsyncIterable[str]:
        said = [
            (m.role, m.text_content or "")
            for m in chat_ctx.items
            if isinstance(m, llm.ChatMessage) and m.role in ("user", "assistant")
        ]
        # Everything the customer said since the agent last spoke, with spoken emails written out ("pro dot
        # Priya at example dot com" → "pro.priya@example.com": what the screen shows and the credential checks
        # see). None when they paused mid-email or mid-PIN: stay quiet and let them finish.
        text = customer_turn(said)
        if not text:
            return
        self.said_goodbye = small_talk(text) == "bye"
        turn_id = str(uuid.uuid4())
        self.current_turn_id = turn_id
        # how long end-of-turn detection took: the first-audio time counts from when the customer stopped
        eou_ms = (await self.on_turn_start(turn_id)) if self.on_turn_start is not None else None
        store = self.deps.store
        try:
            async with store.turn_lock(self.session_id):
                await store.begin_turn(turn_id, self.session_id)
                ctx = TurnContext(
                    session_id=self.session_id,
                    turn_id=turn_id,
                    mode="voice",
                    preemptive=False,
                    deps=self.deps,
                )
                tracer = Tracer(self.session_id, turn_id, [db_sink(self.deps.pool)])

                async def first_speech(ms: float, filler: bool) -> None:
                    # "first audio" = end of turn + this + text-to-speech's first byte (added when it reports)
                    base = (eou_ms or 0.0) + ms
                    self.first_audio = (turn_id, base, filler)
                    event = {"type": "first_audio", "ms": round(base), "filler": filler}
                    await self.publish({"turn_id": turn_id, "event": event})
                    await tracer.record_external(
                        "tts", "first speech", duration_ms=ms, attrs={"filler": filler}
                    )

                speech = events_to_speech(
                    run_turn(ctx, text),
                    self.publish,
                    turn_id=turn_id,
                    user_text=text,
                    on_first_speech=first_speech,
                )
                # aclosing: on barge-in LiveKit closes us; close the bridge (and run_turn) right away.
                async with aclosing(speech) as pieces:  # type: ignore[type-var]
                    async for piece in pieces:
                        yield piece
        except SessionBusy:
            yield "One moment, I'm still finishing your previous request."


async def warm_up(deps: Deps, turn_detector: Any) -> None:
    """Runs while the greeting plays. Cold, the first end-of-turn prediction hit its 3 s timeout and the first
    model call waited on a new connection, so the first answer came ~8 s after the customer stopped. One
    throwaway prediction and one classifier call make the first real turn as fast as the rest."""
    from livekit.agents import llm as lk_llm

    from core.orchestrator.guards import classify_intent

    chat = lk_llm.ChatContext.empty()
    chat.add_message(role="user", content="Hi, I have a question about my account.")
    results = await asyncio.gather(
        turn_detector.predict_end_of_turn(chat, timeout=10),
        classify_intent(deps.llm, deps.classifier_model, "hello", None, False),
        return_exceptions=True,
    )
    for r in results:
        if isinstance(r, BaseException):
            log.warning("voice warm-up step failed: %r", r)


def build_session(proc: JobProcess, turn_detector: Any) -> AgentSession[Any]:
    s = get_settings()
    return AgentSession(
        vad=proc.userdata["vad"],
        # smart_format: spoken emails/numbers arrive formatted ("two two two two" → 2222, "pro dot priya at
        # example dot com" → pro.priya@example.com), which makes voice verification reliable. Keys from env.
        # keyterm prompting (Nova-3): bias recognition toward our vocabulary, so "example dot com" isn't
        # heard as "directexample dot com" and order IDs/PINs come through cleanly.
        stt=deepgram.STT(model="nova-3", language="en-US", smart_format=True, keyterm=STT_KEYTERMS),
        # Placeholder: LiveKit only runs the reply pipeline when an LLM object is present. It is never
        # called; SupportAgent.llm_node replaces it with our orchestrator.
        llm=lk_openai.LLM(model=s.llm_model),
        # Two text-to-speech providers: if one fails mid-call (an outage, or a 402 when credits run out, which
        # once ended a call with "voice unavailable"), the other takes over and the call keeps going.
        tts=agents.tts.FallbackAdapter(
            [cartesia.TTS(model="sonic-3"), deepgram.TTS(model="aura-2-thalia-en")], max_retry_per_tts=0
        ),
        turn_handling=TurnHandlingOptions(
            turn_detection=turn_detector,  # end-of-turn model: words, not just silence
            # 0.3 s: the end-of-turn model still holds back on unfinished sentences, and a pause mid-email
            # or mid-PIN is joined with the rest (bridge.customer_turn). 1.5 s cap: longer than a normal
            # thinking pause, and at 3.0 s a wrong "not finished" guess left callers in silence
            endpointing={"mode": "fixed", "min_delay": 0.3, "max_delay": 1.5},
            interruption={
                "enabled": True,
                "mode": "vad",  # self-contained barge-in detection (no extra hosted service)
                # 0.35 s and one transcribed word: at 0.5 s and 2 words the agent kept talking for 2-3 words
                # after the caller started. Speaker echo is handled by the browser's echo cancellation and
                # the echo guard (bridge.customer_turn); a noise that stops it resumes the reply (below).
                "min_duration": 0.35,
                "min_words": 1,
                "resume_false_interruption": True,  # resume if the "interruption" was just noise
                "false_interruption_timeout": 1.0,
            },
            # Off on purpose: llm_node can't tell a speculative run from the real one, so a write could
            # run speculatively. Costs ~0.2–0.4 s per turn (README trade-off).
            preemptive_generation={"enabled": False},
        ),
        user_away_timeout=15.0,
    )


@server.rtc_session(agent_name=AGENT_NAME)
async def entrypoint(ctx: JobContext) -> None:
    meta = json.loads(ctx.job.metadata or "{}")
    session_id = meta.get("session_id")
    deps = await get_deps()
    if not session_id or not await deps.store.exists(session_id):
        log.warning("voice job without a valid session_id: %r", meta)
        return

    async def publish(envelope: dict[str, Any]) -> None:
        await ctx.room.local_participant.publish_data(
            json.dumps(envelope, default=str).encode(), reliable=True, topic=EVENTS_TOPIC
        )

    pending_eou = PendingSpans()

    async def file_pending_under(turn_id: str) -> float | None:
        """Files the end-of-turn span under the turn it started; returns its delay in ms (first audio
        counts from when the customer stopped talking)."""
        tracer = Tracer(session_id, turn_id, [db_sink(deps.pool)])
        eou_ms = None
        for (kind, name, ms, attrs), ended_at in pending_eou.drain():
            await tracer.record_external(kind, name, duration_ms=ms, attrs=attrs, ended_at=ended_at)
            if kind == "eou":
                eou_ms = float(attrs.get("end_of_utterance_delay_ms", ms))
        return eou_ms

    agent = SupportAgent(deps, session_id, publish, on_turn_start=file_pending_under)
    turn_detector = MultilingualModel()
    session = build_session(ctx.proc, turn_detector)
    tasks: set[asyncio.Task[Any]] = set()

    def spawn(coro: Any) -> asyncio.Task[Any]:
        t = asyncio.create_task(coro)
        tasks.add(t)
        t.add_done_callback(tasks.discard)
        return t

    async def end_call(message: str) -> None:
        with contextlib.suppress(Exception):
            await session.say(message, allow_interruptions=False)
        await publish({"turn_id": None, "event": {"type": "voice_ended", "reason": message}})
        ctx.shutdown(reason=message)

    @session.on("metrics_collected")
    def _on_metrics(ev: Any) -> None:
        spec = to_span(ev.metrics)
        if spec is None:
            return
        kind, name, ms, attrs = spec
        usage = Usage(
            model="", stt_seconds=attrs.get("stt_seconds", 0.0), tts_chars=attrs.get("characters", 0)
        )
        attrs["cost_usd"] = round(cost_usd(usage, deps.pricing), 6)
        if kind == "eou":  # belongs to the turn that is about to start, not the previous one
            pending_eou.add(spec, ended_at=datetime.now(UTC))
            return
        tracer = Tracer(session_id, agent.current_turn_id or f"voice-{session_id[:8]}", [db_sink(deps.pool)])
        spawn(tracer.record_external(kind, name, duration_ms=ms, attrs=attrs))
        first = agent.first_audio
        if kind == "tts" and first is not None and first[0] == agent.current_turn_id:
            agent.first_audio = None  # the turn's first audio: add text-to-speech's real first-byte time
            ms_total = round(first[1] + float(attrs.get("ttfb_ms", 0)))
            event = {"type": "first_audio", "ms": ms_total, "filler": first[2]}
            spawn(publish({"turn_id": first[0], "event": event}))

    @session.on("conversation_item_added")
    def _on_item(ev: Any) -> None:
        item = ev.item
        tid = agent.current_turn_id
        if getattr(item, "role", None) == "assistant" and getattr(item, "interrupted", False) and tid:
            spoken = item.text_content or ""
            spawn(record_interruption(deps.store, session_id, tid, spoken))
            spawn(publish({"turn_id": tid, "event": {"type": "interrupted", "spoken": spoken}}))

    away: dict[str, asyncio.Task[Any] | None] = {"timer": None}

    async def hang_up() -> None:
        ended = {"type": "voice_ended", "reason": "Call ended. Thanks for calling."}
        await publish({"turn_id": None, "event": ended})
        ctx.shutdown(reason="customer said goodbye")

    @session.on("agent_state_changed")
    def _on_agent_state(ev: Any) -> None:
        # The goodbye reply has finished playing: end the call, so the agent doesn't keep talking.
        if agent.said_goodbye and ev.old_state == "speaking" and ev.new_state != "speaking":
            agent.said_goodbye = False
            spawn(hang_up())

    @session.on("user_state_changed")
    def _on_user_state(ev: Any) -> None:
        if ev.new_state == "away":
            # The nudge isn't part of the last turn: if it's cut off, it must not overwrite that turn's reply
            # (a cut-off "Are you still there?" once replaced the agent's goodbye in the transcript).
            agent.current_turn_id = None
            session.say(NUDGE)  # schedules itself and returns a handle, not a coroutine

            async def hang_up_later() -> None:
                await asyncio.sleep(AWAY_HANGUP_S)
                await end_call(GOODBYE_IDLE)

            away["timer"] = spawn(hang_up_later())
        elif away["timer"] is not None:
            away["timer"].cancel()
            away["timer"] = None

    @session.on("error")
    def _on_error(ev: Any) -> None:
        if not getattr(ev.error, "recoverable", True):
            log.error("voice pipeline failed: %s", ev.error)
            spawn(
                publish(
                    {
                        "turn_id": None,
                        "event": {
                            "type": "error",
                            "kind": "upstream",
                            "retryable": False,
                            "user_message": "Voice unavailable — continuing in chat.",
                        },
                    }
                )
            )
            ctx.shutdown(reason="voice pipeline error")

    async def on_shutdown(reason: str = "") -> None:
        await drain_background()  # shielded writes finish before the process moves on
        with contextlib.suppress(Exception):
            await deps.store.set_mode(session_id, "text")

    ctx.add_shutdown_callback(on_shutdown)

    await session.start(room=ctx.room, agent=agent)
    await deps.store.set_mode(session_id, "voice")
    history = await deps.store.all_messages(session_id)
    spawn(warm_up(deps, turn_detector))  # alongside the greeting, so the first real turn isn't cold
    await session.say(WELCOME_BACK if history else GREETING)

    async def time_limit() -> None:
        await asyncio.sleep(MAX_SESSION_S)
        await end_call(GOODBYE_LIMIT)

    spawn(time_limit())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    agents.cli.run_app(server)
