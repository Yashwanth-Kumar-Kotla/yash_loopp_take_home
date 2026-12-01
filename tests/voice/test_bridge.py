"""Voice bridge: AgentEvents → speakable text + data-channel envelopes, filler, barge-in bookkeeping.
No LiveKit server needed: the bridge is plain asyncio around run_turn."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import Any

import asyncpg
import pytest

from core.orchestrator import prompts
from core.orchestrator.background import drain_background
from core.orchestrator.events import (
    AgentEvent,
    StatusEvent,
    TokenEvent,
    ToolEndEvent,
    ToolStartEvent,
    TurnEndEvent,
)
from core.orchestrator.run import TurnContext, run_turn
from core.pricing import Usage
from services.voice_agent.bridge import events_to_speech, record_interruption
from tests.core.test_orchestrator import VERIFY, FakeLLM, make_deps


class Recorder:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def __call__(self, envelope: dict[str, Any]) -> None:
        self.sent.append(envelope)


async def scripted(*items: AgentEvent | float) -> AsyncIterator[AgentEvent]:
    for it in items:
        if isinstance(it, float):
            await asyncio.sleep(it)
        else:
            yield it


END = TurnEndEvent(turn_id="t", text="", usage=Usage(model="m"), cost_usd=0, latency_ms=1, ttft_ms=1)


async def collect(gen: AsyncIterator[str]) -> list[str]:
    return [t async for t in gen]


async def test_yields_only_tokens_and_publishes_all() -> None:
    pub = Recorder()
    out = await collect(
        events_to_speech(
            scripted(
                ToolStartEvent(name="search_policies", label="Searching…"),
                ToolEndEvent(name="search_policies", ok=True, duration_ms=5),
                TokenEvent(text="Refunds "),
                TokenEvent(text="take 5 days."),
                END,
            ),
            pub,
            turn_id="t",
            user_text="how long?",
            filler_after_s=10,
        )
    )
    assert "".join(out) == "Refunds take 5 days."  # speech arrives in whole words
    kinds = [e["event"]["type"] for e in pub.sent]
    assert kinds == ["turn_start", "tool_start", "tool_end", "token", "token", "turn_end"]
    assert pub.sent[0]["event"]["text"] == "how long?"
    assert all(e["turn_id"] == "t" for e in pub.sent)


async def test_filler_after_threshold_when_tool_running() -> None:
    out = await collect(
        events_to_speech(
            scripted(
                ToolStartEvent(name="verify_customer", label="Verifying…"),
                0.15,
                ToolEndEvent(name="verify_customer", ok=True, duration_ms=150),
                TokenEvent(text="Hi Priya."),
                END,
            ),
            Recorder(),
            turn_id="t",
            user_text="x",
            filler_after_s=0.05,
        )
    )
    assert out[0].strip() in prompts.FILLER_GENERIC
    assert "".join(out[1:]) == "Hi Priya."


async def test_no_filler_when_token_fast() -> None:
    out = await collect(
        events_to_speech(
            scripted(ToolStartEvent(name="verify_customer", label="Verifying…"), TokenEvent(text="Hi."), END),
            Recorder(),
            turn_id="t",
            user_text="x",
            filler_after_s=0.2,
        )
    )
    assert out == ["Hi."]


async def test_filler_spoken_once_per_turn() -> None:
    out = await collect(
        events_to_speech(
            scripted(
                ToolStartEvent(name="verify_customer", label="V"),
                0.12,
                ToolEndEvent(name="verify_customer", ok=True, duration_ms=1),
                ToolStartEvent(name="search_policies", label="S"),
                0.12,
                TokenEvent(text="Done."),
                END,
            ),
            Recorder(),
            turn_id="t",
            user_text="x",
            filler_after_s=0.05,
        )
    )
    assert sum(1 for t in out if t.strip() in prompts.FILLER_GENERIC) == 1


async def test_interrupt_during_refund_commits_once(pool: asyncpg.Pool) -> None:
    """Review Focus 2: the customer barges in right as the confirmed refund starts. It must commit exactly
    once, and the history must show the agent's reply as interrupted."""
    llm = FakeLLM(
        [
            VERIFY,
            ("search_policies", {"query": "refund"}),
            ("issue_refund", {"order_id": "ORD-1182", "amount": "79", "reason": "x"}),
            "Confirm?",
            "Done, your refund of seventy-nine dollars is on its way to your card.",
        ],
        intents=["in_scope", "affirm"],
    )
    deps = make_deps(pool, llm)
    sid = await deps.store.create_session()
    async for _ in run_turn(
        TurnContext(session_id=sid, turn_id=str(uuid.uuid4()), mode="text", preemptive=False, deps=deps),
        "pro.priya@example.com 2222 refund ORD-1182",
    ):
        pass

    tid = str(uuid.uuid4())
    pub = Recorder()
    speech = events_to_speech(
        run_turn(TurnContext(session_id=sid, turn_id=tid, mode="voice", preemptive=False, deps=deps), "yes"),
        pub,
        turn_id=tid,
        user_text="yes",
        filler_after_s=5,
    )
    spoken = ""
    async for piece in speech:
        spoken += piece
        break  # barge-in after the first spoken words
    await speech.aclose()
    await drain_background()
    await record_interruption(deps.store, sid, tid, spoken_text=spoken)

    assert await pool.fetchval("SELECT count(*) FROM refunds") == 1
    rows = await pool.fetch(
        "SELECT content, interrupted FROM messages WHERE session_id = $1::uuid AND turn_id = $2::uuid "
        "AND role = 'assistant' AND tool_name IS NULL",
        sid,
        tid,
    )
    assert len(rows) == 1 and rows[0]["interrupted"] and rows[0]["content"] == spoken.strip()
    assert any(e["event"]["type"] == "tool_start" and e["event"]["name"] == "issue_refund" for e in pub.sent)


async def test_record_interruption_inserts_when_reply_not_yet_saved(pool: asyncpg.Pool) -> None:
    deps = make_deps(pool, FakeLLM([]))
    sid = await deps.store.create_session()
    tid = str(uuid.uuid4())
    await record_interruption(deps.store, sid, tid, spoken_text="Your refund is")
    msgs = await deps.store.all_messages(sid)
    assert [(m.role, m.content, m.interrupted, m.mode) for m in msgs] == [
        ("assistant", "Your refund is", True, "voice")
    ]


async def test_metrics_eou_to_span() -> None:
    from livekit.agents.metrics import EOUMetrics, TTSMetrics

    from services.voice_agent.metrics import to_span

    eou = EOUMetrics(
        timestamp=0, end_of_utterance_delay=0.42, transcription_delay=0.18, on_user_turn_completed_delay=0.0
    )
    kind, name, ms, attrs = to_span(eou)  # type: ignore[misc]
    assert (kind, name, round(ms)) == ("eou", "end of turn", 420)
    assert attrs["transcription_delay_ms"] == 180
    tts = TTSMetrics(
        label="cartesia",
        request_id="r",
        timestamp=0,
        ttfb=0.11,
        duration=0.9,
        audio_duration=2.0,
        characters_count=64,
        cancelled=False,
        streamed=True,
    )
    kind, name, ms, attrs = to_span(tts)  # type: ignore[misc]
    assert kind == "tts" and attrs["ttfb_ms"] == 110 and attrs["characters"] == 64


async def test_filler_counts_from_turn_start_when_a_tool_starts_late() -> None:
    """Live test: G1 took ~950 ms before the first tool; a filler timed from tool start came too late."""
    out = await collect(
        events_to_speech(
            scripted(
                0.12,
                ToolStartEvent(name="verify_customer", label="V"),
                0.05,
                ToolEndEvent(name="verify_customer", ok=True, duration_ms=1),
                TokenEvent(text="Hi."),
                END,
            ),
            Recorder(),
            turn_id="t",
            user_text="x",
            filler_after_s=0.1,
        )
    )
    assert out[0].strip() in prompts.FILLER_GENERIC  # spoken as soon as the (late) tool starts


async def test_no_filler_for_fast_tool_turns() -> None:
    out = await collect(
        events_to_speech(
            scripted(ToolStartEvent(name="search_policies", label="S"), TokenEvent(text="Quick."), END),
            Recorder(),
            turn_id="t",
            user_text="x",
            filler_after_s=0.2,
        )
    )
    assert out == ["Quick."]


def test_end_of_turn_spans_wait_for_the_turn_they_belong_to() -> None:
    """LiveKit reports the end-of-turn delay BEFORE our reply (and its turn id) starts. It must be filed under
    the NEW turn, with its original timestamp, not under whatever turn ran before."""
    from datetime import UTC, datetime

    from services.voice_agent.metrics import PendingSpans

    pending = PendingSpans()
    t = datetime(2026, 11, 27, 18, 0, 0, tzinfo=UTC)
    pending.add(("eou", "end of turn", 420.0, {"transcription_delay_ms": 180}), ended_at=t)
    drained = pending.drain()
    assert drained == [(("eou", "end of turn", 420.0, {"transcription_delay_ms": 180}), t)]
    assert pending.drain() == []


async def test_filler_while_the_scope_check_runs_as_a_model_call() -> None:
    """Live call: the scope check alone took up to 1.5 s with no tool started, and the customer heard 2-8 s of
    silence. While that check runs (it sends a status event), a generic filler covers it."""
    out = await collect(
        events_to_speech(
            scripted(StatusEvent(label="Checking your request…"), 0.15, TokenEvent(text="Hi."), END),
            Recorder(),
            turn_id="t",
            user_text="x",
            filler_after_s=0.05,
        )
    )
    assert out[0].strip() in prompts.FILLER_GENERIC
    assert out[1:] == ["Hi."]


async def test_no_filler_when_no_work_is_running_however_slow() -> None:
    """A filler is audio the answer queues behind: only real work (a tool, a model check) gets one."""
    out = await collect(
        events_to_speech(
            scripted(0.15, TokenEvent(text="Hi."), END),
            Recorder(),
            turn_id="t",
            user_text="x",
            filler_after_s=0.02,
        )
    )
    assert out == ["Hi."]


async def test_generic_fillers_vary_between_turns() -> None:
    said = set()
    for _ in range(len(prompts.FILLER_GENERIC)):
        out = await collect(
            events_to_speech(
                scripted(StatusEvent(label="Checking your request…"), 0.08, TokenEvent(text="Hi."), END),
                Recorder(),
                turn_id="t",
                user_text="x",
                filler_after_s=0.02,
            )
        )
        said.add(out[0].strip())
    assert said == set(prompts.FILLER_GENERIC)


async def test_screen_gets_written_email_and_speech_gets_spoken_one() -> None:
    """Live call: the chat showed "pro dot priya at example dot com". The screen now shows the address as
    written, and only the audio says it the spoken way, even when the address arrives split across tokens."""
    rec = Recorder()
    out = await collect(
        events_to_speech(
            scripted(
                TokenEvent(text="I heard pro."),
                TokenEvent(text="priya@exam"),
                TokenEvent(text="ple.com. Is that right? Your reference is RF-9cc58722"),
                END,
            ),
            rec,
            turn_id="t",
            user_text="x",
            filler_after_s=5,
        )
    )
    said = "".join(out)
    assert said == (
        "I heard pro dot priya at example dot com. Is that right? Your reference is R F ending in 8 7 2 2"
    )
    shown = "".join(e["event"]["text"] for e in rec.sent if e["event"]["type"] == "token")
    assert shown == "I heard pro.priya@example.com. Is that right? Your reference is RF-9cc58722"


def test_customer_words_since_the_agent_last_spoke_are_joined() -> None:
    """Live call: "My email is pro dot pia." (pause) "At example dot com, and my PIN is 2222…" arrived as two
    turns. The agent waits on the first and answers both as one message."""
    from services.voice_agent.bridge import customer_turn

    said = [
        ("assistant", "Hi, this is Nimbus support."),
        ("user", "My email is pro dot priya."),
    ]
    assert customer_turn(said) is None  # unfinished: stay quiet and wait for the rest
    said.append(("user", "At example dot com, and my PIN is 2222."))
    assert customer_turn(said) == "My email is pro.priya@example.com, and my PIN is 2222."
    said.append(("assistant", "I heard pro.priya@example.com. Is that right?"))
    said.append(("user", "Yes."))
    assert customer_turn(said) == "Yes."


async def test_first_speech_is_reported_once_with_whether_it_was_a_filler() -> None:
    """Time to first audio: the moment the first words (filler or answer) go to text-to-speech."""
    seen: list[tuple[float, bool]] = []

    async def first(ms: float, filler: bool) -> None:
        seen.append((ms, filler))

    out = await collect(
        events_to_speech(
            scripted(StatusEvent(label="Checking your request…"), 0.1, TokenEvent(text="Hi there."), END),
            Recorder(),
            turn_id="t",
            user_text="x",
            filler_after_s=0.03,
            on_first_speech=first,
        )
    )
    assert out[0].strip() in prompts.FILLER_GENERIC
    assert len(seen) == 1 and seen[0][1] is True and 20 <= seen[0][0] < 90


async def test_no_filler_before_a_fixed_answer() -> None:
    """Live call: "Bye, thank you." → "Let me check that." → "You're welcome!". Once G1 has said the turn
    gets a fixed answer, no filler plays even if that answer is slow to arrive."""
    from core.orchestrator.events import GuardEvent

    out = await collect(
        events_to_speech(
            scripted(
                GuardEvent(layer="G1", decision="chitchat"), 0.15, TokenEvent(text="You're welcome!"), END
            ),
            Recorder(),
            turn_id="t",
            user_text="Bye, thank you.",
            filler_after_s=0.05,
        )
    )
    assert "".join(out) == "You're welcome!"


async def test_speech_does_not_wait_for_screen_updates() -> None:
    """Live call: a fixed answer waited up to 1.3 s after it was ready while events reached the phone."""

    class SlowPhone(Recorder):
        async def __call__(self, envelope: dict[str, Any]) -> None:
            await asyncio.sleep(0.2)  # a slow data channel
            await super().__call__(envelope)

    phone = SlowPhone()
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    speech = events_to_speech(
        scripted(ToolStartEvent(name="search_policies", label="S"), TokenEvent(text="Hi. "), END),
        phone,
        turn_id="t",
        user_text="x",
        filler_after_s=5,
    )
    first = await speech.__anext__()
    assert first == "Hi. " and loop.time() - t0 < 0.1  # not 3 x 0.2 s of screen updates
    async for _ in speech:
        pass
    assert [e["event"]["type"] for e in phone.sent] == ["turn_start", "tool_start", "token", "turn_end"]


@pytest.mark.parametrize(
    ("agent", "heard", "echo"),
    [
        ("One moment. Thanks, I can help with billing.", "Yes. One moment. Thanks.", True),  # live call
        ("Let me check that. How can I help?", "Let me check", True),
        ("Sure, I can help with billing. What do you need?", "I can help with billing.", True),
        ("Just to confirm: refund seventy-nine dollars. Should I go ahead?", "Yes, go ahead.", False),
        ("Should I go ahead?", "go ahead", False),  # a plain answer is never an echo
        ("Your plan is Pro.", "What's my plan?", False),
        ("I can help with billing or refunds.", "help with billing please", False),
    ],
)
def test_the_agents_own_words_heard_back_are_not_a_turn(agent: str, heard: str, echo: bool) -> None:
    """On laptop speakers the mic picked up the agent ("Let me check", "One moment. Thanks") and the agent
    answered itself in a loop. Words the agent just said, heard back, don't start a turn."""
    from services.voice_agent.bridge import customer_turn

    said = [("user", "hi"), ("assistant", agent), ("user", heard)]
    assert (customer_turn(said) is None) is echo


async def test_answer_drops_its_own_opener_after_a_filler() -> None:
    """'Sure.' then 'Sure, you're on Pro.' is a stutter: the answer's opener is dropped, in speech only."""
    pub = Recorder()
    out = await collect(
        events_to_speech(
            scripted(
                ToolStartEvent(name="get_account_overview", label="A"),
                0.12,
                TokenEvent(text="Sure, "),
                TokenEvent(text="you're on Pro."),
                END,
            ),
            pub,
            turn_id="t",
            user_text="x",
            filler_after_s=0.05,
        )
    )
    assert out[0].strip() in prompts.FILLER_GENERIC
    assert "".join(out[1:]) == "you're on Pro."
    shown = "".join(e["event"]["text"] for e in pub.sent if e["event"]["type"] == "token")
    assert shown == "Sure, you're on Pro."  # the screen keeps the written answer


async def test_opener_kept_without_a_filler() -> None:
    out = await collect(
        events_to_speech(
            scripted(TokenEvent(text="Okay, "), TokenEvent(text="done."), END),
            Recorder(),
            turn_id="t",
            user_text="x",
            filler_after_s=5,
        )
    )
    assert "".join(out) == "Okay, done."
