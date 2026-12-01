"""G1 tail latency: in production its p95 sat at the 1.5 s timeout (one slow request). A second, identical
request after a short wait cuts that tail: whichever answers first is used."""

import asyncio
import time
from typing import Any

from core.orchestrator.guards import IntentResult, classify_intent
from core.pricing import Usage


class DelayedClassifier:
    def __init__(self, delays: list[float]) -> None:
        self.delays = list(delays)
        self.calls = 0
        self.cancelled = 0

    async def complete_json(self, messages: Any, schema: Any, *, timeout_s: float, model: Any = None) -> Any:
        delay = self.delays[self.calls]
        self.calls += 1
        try:
            await asyncio.wait_for(asyncio.sleep(delay), timeout_s)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        return IntentResult(intent="in_scope", needs_account=False, needs_kb=True), Usage(model="m")


async def test_fast_answer_sends_one_request() -> None:
    llm = DelayedClassifier([0.05])
    result, _, timed_out = await classify_intent(llm, "m", "hi", None, False, hedge_after_s=0.2)
    assert llm.calls == 1 and not timed_out and result.needs_kb


async def test_slow_first_request_is_hedged_and_the_faster_answer_wins() -> None:
    llm = DelayedClassifier([1.0, 0.05])
    t0 = time.perf_counter()
    result, _, timed_out = await classify_intent(llm, "m", "hi", None, False, hedge_after_s=0.1)
    elapsed = time.perf_counter() - t0
    assert llm.calls == 2 and not timed_out and result.needs_kb
    assert elapsed < 0.4  # ~0.15 s instead of 1.0 s
    await asyncio.sleep(0)
    assert llm.cancelled == 1  # the slow one is cancelled, not left running


async def test_both_slow_still_fails_open_at_the_deadline() -> None:
    llm = DelayedClassifier([5.0, 5.0])
    result, usage, timed_out = await classify_intent(
        llm, "m", "hi", None, False, hedge_after_s=0.05, timeout_s=0.2
    )
    assert timed_out and result.intent == "in_scope" and usage is None
    # fail open, but never unguarded: the answer must come from a policy search (G2 thresholds still apply)
    assert result.needs_kb is True
