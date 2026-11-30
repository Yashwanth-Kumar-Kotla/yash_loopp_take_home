"""Bridge between our orchestrator (run_turn → AgentEvents) and LiveKit's voice pipeline (text → TTS).

- yields only the reply text, which LiveKit speaks sentence by sentence
- publishes EVERY event (except spans, which go to the DB/trace stream) to the browser over the data
  channel, wrapped as {"turn_id", "event"}, so the voice UI reuses the exact chat reducer
- speaks a short filler once if no words have come for a while: tool-aware once a tool is running, and a
  generic one ("One moment.") if the turn is slow before any tool starts. The gap is otherwise silent.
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
from core.orchestrator.speech import dictation_unfinished, speakable, written_emails

Publish = Callable[[dict[str, Any]], Awaitable[None]]
# Measured from TURN START: in the live test the first tool started only after a ~950 ms scope check, so a
# filler timed from the tool's start came too late and the customer spoke into the silence.
FILLER_AFTER_S = 0.4
# Live call: no tool had started yet (scope check up to 1.5 s), so no filler played and the customer heard
# 2-8 s of silence after they stopped talking. Any turn still silent at 0.35 s gets a generic filler: about
# 0.45 s to first audio after the end-of-turn decision (speech starts ~0.1 s after the text), while replies
# that start sooner skip it.
IDLE_FILLER_AFTER_S = 0.35
_DONE = object()
_generic = itertools.cycle(prompts.FILLER_GENERIC)


async def events_to_speech(
    events: AsyncIterator[AgentEvent],
    publish: Publish,
    *,
    turn_id: str,
    user_text: str,
    filler_after_s: float = FILLER_AFTER_S,
    idle_filler_after_s: float = IDLE_FILLER_AFTER_S,
    on_first_speech: Callable[[float, bool], Awaitable[None]] | None = None,
) -> AsyncIterator[str]:
    async def send(event: dict[str, Any]) -> None:
        with contextlib.suppress(Exception):  # a UI glitch must never break the spoken reply
            await publish({"turn_id": turn_id, "event": event})

    await send({"type": "turn_start", "text": user_text})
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
    spoke = filler_done = False
    last_tool: str | None = None
    held = ""  # the tail of the reply that isn't a whole word yet
    reported = False

    async def first_speech(*, filler: bool) -> None:
        """Time to first audio: the first words, filler or answer, handed to text-to-speech (once)."""
        nonlocal reported
        if reported or on_first_speech is None:
            return
        reported = True
        with contextlib.suppress(Exception):  # metrics must never break the spoken reply
            await on_first_speech((loop.time() - started) * 1000, filler)

    try:
        while True:
            waiting = not spoke and not filler_done
            after = filler_after_s if last_tool is not None else idle_filler_after_s
            remaining = max(0.0, after - (loop.time() - started))
            try:
                item = await (asyncio.wait_for(queue.get(), remaining) if waiting else queue.get())
            except TimeoutError:
                filler_done = True
                filler = prompts.FILLER.get(last_tool or "") if last_tool else None
                await first_speech(filler=True)
                yield (filler or next(_generic)) + " "
                continue
            if item is _DONE:
                break
            if isinstance(item, Exception):
                raise item
            ev: AgentEvent = item
            if ev.type == "span":
                continue
            await send(ev.model_dump(mode="json"))
            if ev.type == "tool_start":
                last_tool = ev.name
            elif ev.type == "token":
                spoke = True
                # The screen gets the text as written (the event above); speech gets it speakable. Emails and
                # IDs can arrive split across tokens, so only whole words go to speech.
                held += ev.text
                cut = max(held.rfind(" "), held.rfind("\n")) + 1
                if cut:
                    piece, held = held[:cut], held[cut:]
                    await first_speech(filler=False)
                    yield speakable(piece)
            elif ev.type == "error":
                spoke = True
                if held:
                    await first_speech(filler=False)
                    yield speakable(held)
                    held = ""
                await first_speech(filler=False)
                yield ev.user_message
        if held:
            await first_speech(filler=False)
            yield speakable(held)
    finally:
        # Barge-in or end of turn: cancel the pump, which closes run_turn and runs its cleanup
        # (facts persisted, shielded writes finish in the background).
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task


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
    asked = bool(re.search(r"\be-?mail\b", agent_last, re.IGNORECASE))
    if not joined or dictation_unfinished(joined, asked_for_email=asked):
        return None
    return joined
