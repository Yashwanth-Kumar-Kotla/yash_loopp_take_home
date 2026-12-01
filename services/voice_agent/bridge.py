"""Bridge between our orchestrator (run_turn → AgentEvents) and LiveKit's voice pipeline (text → TTS).

- yields only the reply text, which LiveKit speaks sentence by sentence
- publishes EVERY event (except spans, which go to the DB/trace stream) to the browser over the data
  channel, wrapped as {"turn_id", "event"}, so the voice UI reuses the exact chat reducer
- speaks a short acknowledgment ("Sure.") once while a tool or a model check runs and no words have come
  yet, so the caller isn't left in silence. Fast turns never get one.
"""

import asyncio
import contextlib
import itertools
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any

from core.memory.store import MemoryStore, StoredMessage
from core.orchestrator import prompts
from core.orchestrator.events import AgentEvent
from core.orchestrator.rules import plain_yes_no
from core.orchestrator.speech import dictation_unfinished, speakable, written_emails

Publish = Callable[[dict[str, Any]], Awaitable[None]]
# A filler only while real work runs: a tool, or the scope check as a model call (it sends a status event).
# Fast turns (fixed copy, local classifier, plain answers) never get one: a filler is ~0.6 s of audio the
# answer queues behind (the answer was already on screen while "One moment." was still being spoken), so
# the filler is a short acknowledgment the answer can follow straight after.
# Measured from turn start.
FILLER_AFTER_S = 0.8
# Turns answered at once with fixed copy (goodbye, thanks, decline, "who are you", handoff): a filler before
# them is wrong ("Let me check that." → "You're welcome!").
_NO_FILLER = {"decline", "chitchat", "assistant_identity", "audio_issue", "human_request", "closing"}
_DONE = object()
_generic = itertools.cycle(prompts.FILLER_GENERIC)
# After "Sure." the answer shouldn't open with its own "Sure," or "Okay," as well.
_OPENER = re.compile(r"^\s*(?:sure|okay|ok|alright|got it)\b[,.!]?\s*", re.IGNORECASE)


async def events_to_speech(
    events: AsyncIterator[AgentEvent],
    publish: Publish,
    *,
    turn_id: str,
    user_text: str,
    filler_after_s: float = FILLER_AFTER_S,
    on_first_speech: Callable[[float, bool], Awaitable[None]] | None = None,
) -> AsyncIterator[str]:
    # Screen updates go out in order from their own task, so speech never waits on the data channel (a fixed
    # answer once waited up to 1.3 s after it was ready while events were delivered to the phone).
    outbox: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    async def publisher() -> None:
        while (event := await outbox.get()) is not None:
            with contextlib.suppress(Exception):  # a UI glitch must never break the spoken reply
                await publish({"turn_id": turn_id, "event": event})

    sender = asyncio.create_task(publisher())
    outbox.put_nowait({"type": "turn_start", "text": user_text})
    queue: asyncio.Queue[Any] = asyncio.Queue()

    async def pump() -> None:
        try:
            async for ev in events:
                queue.put_nowait(ev)
        except Exception as e:  # noqa: BLE001 - surfaced below
            queue.put_nowait(e)
        finally:
            queue.put_nowait(_DONE)

    task = asyncio.create_task(pump())
    loop = asyncio.get_running_loop()
    started = loop.time()
    spoke = filler_done = working = filler_spoken = False
    held = ""  # the tail of the reply that isn't a whole word yet
    answer_started = False
    metrics: list[asyncio.Task[None]] = []

    def first_speech(*, filler: bool) -> None:
        """Time to first audio (first words handed to text-to-speech): recorded once, in the background."""
        if on_first_speech is not None and not metrics:
            metrics.append(asyncio.ensure_future(on_first_speech((loop.time() - started) * 1000, filler)))

    try:
        while True:
            waiting = working and not spoke and not filler_done
            remaining = max(0.0, filler_after_s - (loop.time() - started))
            try:
                item = await (asyncio.wait_for(queue.get(), remaining) if waiting else queue.get())
            except TimeoutError:
                filler_done = filler_spoken = True
                first_speech(filler=True)
                yield next(_generic) + " "
                continue
            if item is _DONE:
                break
            if isinstance(item, Exception):
                raise item
            ev: AgentEvent = item
            if ev.type == "span":
                continue
            outbox.put_nowait(ev.model_dump(mode="json"))
            if ev.type == "guard" and ev.layer == "G1" and ev.decision in _NO_FILLER:
                filler_done = True  # answered at once with fixed copy
            elif ev.type == "tool_start":
                working = True
            elif ev.type == "status":
                working = True
            elif ev.type == "token":
                spoke = True
                # The screen gets the text as written (the event above); speech gets it speakable. Emails and
                # IDs can arrive split across tokens, so only whole words go to speech.
                held += ev.text
                cut = max(held.rfind(" "), held.rfind("\n")) + 1
                if cut:
                    piece, held = held[:cut], held[cut:]
                    if filler_spoken and not answer_started:
                        piece = _OPENER.sub("", piece)
                    answer_started = True
                    first_speech(filler=False)
                    if piece:
                        yield speakable(piece)
            elif ev.type == "error":
                spoke = True
                if held:
                    first_speech(filler=False)
                    yield speakable(held)
                    held = ""
                first_speech(filler=False)
                yield ev.user_message
        if held:
            first_speech(filler=False)
            yield speakable(held)
    finally:
        # Barge-in or end of turn: cancel the pump, which closes run_turn and runs its cleanup
        # (facts persisted, shielded writes finish in the background). Pending screen updates still go out.
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
        outbox.put_nowait(None)
        with contextlib.suppress(asyncio.TimeoutError, Exception):
            await asyncio.wait_for(asyncio.shield(sender), 2.0)
        for m in metrics:
            with contextlib.suppress(Exception):
                await m


async def record_interruption(store: MemoryStore, session_id: str, turn_id: str, spoken_text: str) -> None:
    """Keep only what the customer actually heard, flagged interrupted, so the next turn knows."""
    spoken = spoken_text.strip()
    updated = await store.pool.fetchval(
        """UPDATE messages SET interrupted = true, content = $3
           WHERE id = (SELECT id FROM messages WHERE session_id = $1::uuid AND turn_id = $2::uuid
                       AND role = 'assistant' AND tool_name IS NULL ORDER BY id DESC LIMIT 1)
           RETURNING id""",
        session_id,
        turn_id,
        spoken,
    )
    if updated is None and spoken:
        await store.append(
            session_id,
            turn_id,
            StoredMessage(role="assistant", mode="voice", content=spoken, interrupted=True),
        )


def customer_turn(said: Sequence[tuple[str, str]]) -> str | None:
    """What the customer said since the agent last spoke, as one message with spoken emails written out.
    None when it ends mid-dictation (an email without its domain, "my PIN is" without four digits): end of
    turn detection took a pause for the end, so the agent stays quiet and lets them finish."""
    parts: list[str] = []
    agent_last = ""
    for role, text in reversed(said):
        if role == "assistant" and text.strip():  # an empty one is the agent staying quiet: keep joining
            agent_last = text
            break
        if role == "user" and text.strip():
            parts.append(text.strip())
    parts.reverse()
    # "…pro dot priya." + "At example dot com…": the pause became a full stop; drop it so the address joins up
    joined = " ".join([p.rstrip(".,!?") for p in parts[:-1]] + parts[-1:])
    joined = written_emails(joined)
    if agent_last and _is_echo(joined, agent_last):
        return None
    asked = bool(re.search(r"\be-?mail\b", agent_last, re.IGNORECASE))
    if not joined or dictation_unfinished(joined, asked_for_email=asked):
        return None
    return joined


# Words that sit around an echo without changing it ("Yes. One moment. Thanks." is still the agent's words).
_ECHO_FILLER = {"yes", "yeah", "yep", "ok", "okay", "so", "um", "uh", "oh", "and"}


def _is_echo(heard: str, agent: str) -> bool:
    """The agent's own voice picked up by the mic (laptop speakers): what was heard, minus filler words, is
    an exact run of at least two words from the agent's last message. A plain yes/no is never an echo, even
    right after the agent asked "Should I go ahead?"."""
    if plain_yes_no(heard) is not None:
        return False
    said = [w for w in re.findall(r"[a-z0-9']+", heard.lower()) if w not in _ECHO_FILLER]
    words = re.findall(r"[a-z0-9']+", agent.lower())
    n = len(said)
    return n >= 2 and any(words[i : i + n] == said for i in range(len(words) - n + 1))
