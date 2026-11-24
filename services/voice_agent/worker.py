"""LiveKit Agents worker.

Walking-skeleton version (Task 2): an echo agent that repeats the user's words back.
That proves VAD, STT, end of turn, TTS and barge-in end to end without an LLM.
Task 15 replaces EchoAgent with SupportAgent, which is bridged to core.run_turn.
"""

from collections.abc import AsyncIterable

from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, JobProcess, ModelSettings, llm
from livekit.plugins import cartesia, deepgram, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel

AGENT_NAME = "support-agent"


def prewarm(proc: JobProcess) -> None:
    # Load VAD weights once per process, not per call.
    proc.userdata["vad"] = silero.VAD.load(
        activation_threshold=0.5, min_speech_duration=0.1, min_silence_duration=0.35
    )


server = AgentServer(setup_fnc=prewarm)


class EchoAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="Repeat back what the user said.")

    async def llm_node(  # type: ignore[override]
        self, chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
    ) -> AsyncIterable[str]:
        last = next((m for m in reversed(chat_ctx.items) if getattr(m, "role", None) == "user"), None)
        text = last.text_content if last is not None and last.text_content else "I didn't catch that."
        yield f"You said: {text}"


def build_session(proc: JobProcess) -> AgentSession:
    return AgentSession(
        vad=proc.userdata["vad"],
        stt=deepgram.STT(model="nova-3", language="en-US"),
        tts=cartesia.TTS(model="sonic-3"),
        turn_detection=MultilingualModel(),
        min_endpointing_delay=0.4,
        max_endpointing_delay=3.0,
        allow_interruptions=True,
        min_interruption_duration=0.5,
        resume_false_interruption=True,
        preemptive_generation=True,
    )


@server.rtc_session(agent_name=AGENT_NAME)
async def entrypoint(ctx: JobContext) -> None:
    session = build_session(ctx.proc)
    await session.start(room=ctx.room, agent=EchoAgent())
    await session.say("Hi! Echo test is live. Say something and I'll repeat it.")


if __name__ == "__main__":
    agents.cli.run_app(server)
