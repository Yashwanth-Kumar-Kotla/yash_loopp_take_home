"""Bridge between our orchestrator (run_turn → AgentEvents) and LiveKit's voice pipeline (text → TTS).

- yields only the reply text, which LiveKit speaks sentence by sentence
- publishes EVERY event (except spans, which go to the DB/trace stream) to the browser over the data
  channel, wrapped as {"turn_id", "event"}, so the voice UI reuses the exact chat reducer
- speaks a short, tool-aware filler once if a tool is running and no words have come for a while
  (the gap is otherwise silent on a phone-like channel)
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from core.memory.store import MemoryStore, StoredMessage
from core.orchestrator import prompts
from core.orchestrator.events import AgentEvent

Publish = Callable[[dict[str, Any]], Awaitable[None]]
# Measured from TURN START: in the live test the first tool started only after a ~950 ms scope check, so a
# filler timed from the tool's start came too late and the customer spoke into the silence.
FILLER_AFTER_S = 0.4
_DONE = object()


async def events_to_speech(
    events: AsyncIterator[AgentEvent],
    publish: Publish,
    *,
    turn_id: str,
    user_text: str,
    filler_after_s: float = FILLER_AFTER_S,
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
    try:
        while True:
            waiting_on_tool = last_tool is not None and not spoke and not filler_done
            remaining = max(0.0, filler_after_s - (loop.time() - started))
            try:
                item = await (asyncio.wait_for(queue.get(), remaining) if waiting_on_tool else queue.get())
            except TimeoutError:
                filler_done = True
                yield prompts.FILLER.get(last_tool or "", "One moment.") + " "
                continue
            if item is _DONE:
                return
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
                yield ev.text
            elif ev.type == "error":
                spoke = True
                yield ev.user_message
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
