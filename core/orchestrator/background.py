"""Work that outlives the step that started it: rolling summaries, the shadow scope check, a refund write that
must finish even if the customer hangs up, and closing a discarded model stream.

asyncio keeps only weak references to tasks, so an unreferenced task can be garbage-collected mid-flight;
every such task is held here until it finishes. drain_background() waits for all of it (tests, shutdown).
"""

import asyncio
from collections.abc import Coroutine
from typing import Any

from core.tracing.tracer import drain_writes

_TASKS: set[asyncio.Task[Any]] = set()


def track(task: "asyncio.Task[Any]") -> None:
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)


def spawn(coro: Coroutine[Any, Any, Any]) -> None:
    track(asyncio.get_running_loop().create_task(coro))


def background_tasks() -> set[asyncio.Task[Any]]:
    return set(_TASKS)


async def drain_background() -> None:
    while _TASKS:
        await asyncio.gather(*list(_TASKS), return_exceptions=True)
    await drain_writes()
