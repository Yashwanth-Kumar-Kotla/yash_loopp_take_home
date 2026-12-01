"""The speculative first model step.

While the scope check runs, the main model's first step starts too. Its output is buffered: nothing reaches
the customer, and no tool it asks for runs, until the scope check says the turn is in scope. When it is, the
buffered step is replayed and the turn has saved the scope check's latency; when it isn't, the step is
discarded.
"""

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from core.orchestrator.background import track

_END = object()


class Prefetch:
    def __init__(self, stream: AsyncIterator[Any]) -> None:
        self._q: asyncio.Queue[Any] = asyncio.Queue()
        self._head: list[Any] = []
        self._task = asyncio.ensure_future(self._pump(stream))

    async def _pump(self, stream: AsyncIterator[Any]) -> None:
        try:
            async for item in stream:
                self._q.put_nowait(item)
        except asyncio.CancelledError:
            raise
        except BaseException as e:  # noqa: BLE001 - surfaced to the consumer, in order
            self._q.put_nowait(e)
            return
        self._q.put_nowait(_END)

    async def first(self) -> Any:
        """Wait for the first item without consuming it (__aiter__ replays it)."""
        if not self._head:
            self._head.append(await self._q.get())
        return self._head[0]

    async def __aiter__(self) -> AsyncIterator[Any]:
        while True:
            item = self._head.pop(0) if self._head else await self._q.get()
            if item is _END:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    async def cancel(self) -> None:
        """Discard it without waiting: closing a stream that is still generating took 0.5-0.7 s in voice
        calls, and the turn sat idle for it. The close finishes in the background."""
        self._task.cancel()
        track(self._task)
