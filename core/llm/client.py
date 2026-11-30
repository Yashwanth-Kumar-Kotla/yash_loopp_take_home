"""Resilient streaming LLM client (spec §10).

Policy, before the first token only (once text has reached the user we never silently re-send):
  • 429 / 5xx / connection errors → back off 0.5 s, then 1.5 s (±20% jitter, honoring retry-after ≤ 3 s);
    after 2 retries, switch to the fallback model once.
  • First-token timeout → switch to the fallback model once; if that also times out, raise.
  • Anything else after the first token → LLMUnavailable("upstream").
Chaos flags inject a timeout or a 429 for the demo.
"""

import asyncio
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Literal, TypeVar

import openai
from openai import AsyncOpenAI
from openai.lib._pydantic import to_strict_json_schema
from pydantic import BaseModel

from core.chaos import ChaosFlags
from core.pricing import Usage

T = TypeVar("T", bound=BaseModel)
Sleep = Callable[[float], Awaitable[None]]

BACKOFF_S = (0.5, 1.5)
MAX_RETRY_AFTER_S = 3.0
CHAOS_RETRY_AFTER_S = 2.0


class TextDelta(BaseModel):
    text: str


class ToolCallDelta(BaseModel):
    index: int
    id: str | None = None
    name: str | None = None
    args_fragment: str = ""


class UsageDelta(BaseModel):
    usage: Usage


class Done(BaseModel):
    finish_reason: str | None
    model: str


LLMDelta = TextDelta | ToolCallDelta | UsageDelta | Done


class LLMUnavailable(Exception):
    def __init__(
        self,
        kind: Literal["timeout", "rate_limited", "upstream"],
        retry_after: float | None = None,
        detail: str = "",
    ) -> None:
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind = kind
        self.retry_after = retry_after


class _FirstTokenTimeout(Exception):
    pass


# A support agent wants the most likely wording. At the default 1.0, production replies occasionally carried a
# stray foreign-script token or repeated a paragraph.
TEMPERATURE = 0.3


def reasoning_args(model: str) -> dict[str, Any]:
    """GPT-5.x are reasoning models: ask for the least reasoning to keep latency low. With reasoning off
    (gpt-5.1+) or on a non-reasoning model, sampling is set too; gpt-5 with "minimal" rejects temperature."""
    if model.startswith("gpt-5"):
        newer = model.startswith(("gpt-5.1", "gpt-5.2", "gpt-5.4", "gpt-5.5"))
        if newer:
            return {"reasoning_effort": "none", "temperature": TEMPERATURE}
        return {"reasoning_effort": "minimal"}
    return {"temperature": TEMPERATURE}


def _usage(model: str, u: Any) -> Usage:
    details = getattr(u, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) or 0
    return Usage(
        model=model, input_tokens=u.prompt_tokens, output_tokens=u.completion_tokens, cached_tokens=cached
    )


def _retry_after(e: openai.APIStatusError) -> float | None:
    raw = e.response.headers.get("retry-after") if e.response is not None else None
    try:
        return min(float(raw), MAX_RETRY_AFTER_S) if raw else None
    except ValueError:
        return None


class LLMClient:
    def __init__(
        self, client: AsyncOpenAI, model: str, fallback_model: str, *, sleep: Sleep = asyncio.sleep
    ) -> None:
        self._client = client
        self.model = model
        self.fallback_model = fallback_model
        self._sleep = sleep

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        first_token_timeout: float,
        model: str | None = None,
        chaos: ChaosFlags | None = None,
        tool_choice: str | dict[str, Any] = "auto",
    ) -> AsyncIterator[LLMDelta]:
        if chaos is not None:
            if chaos.consume("llm_timeout_next"):
                await self._sleep(0.3)
                raise LLMUnavailable("timeout", detail="injected (demo chaos)")
            if chaos.consume("rate_limit_next"):
                raise LLMUnavailable("rate_limited", retry_after=CHAOS_RETRY_AFTER_S, detail="injected")

        primary = model or self.model
        plan = [primary] * (1 + len(BACKOFF_S)) + [self.fallback_model]
        attempt, timed_out_primary = 0, False
        last_error: LLMUnavailable | None = None
        while attempt < len(plan):
            current = plan[attempt]
            try:
                started = False
                async for delta in self._one(current, messages, tools, tool_choice, first_token_timeout):
                    started = True
                    yield delta
                return
            except _FirstTokenTimeout:
                last_error = LLMUnavailable(
                    "timeout", detail=f"{current} sent no token in {first_token_timeout}s"
                )
                if current == self.fallback_model or timed_out_primary:
                    raise last_error from None
                timed_out_primary = True
                attempt = len(plan) - 1  # jump straight to the fallback
                continue
            except (openai.RateLimitError, openai.InternalServerError, openai.APIConnectionError) as e:
                if started:
                    raise LLMUnavailable("upstream", detail=str(e)) from e
                kind: Literal["rate_limited", "upstream"] = (
                    "rate_limited" if isinstance(e, openai.RateLimitError) else "upstream"
                )
                ra = _retry_after(e) if isinstance(e, openai.APIStatusError) else None
                last_error = LLMUnavailable(kind, retry_after=ra, detail=str(e))
                if attempt < len(BACKOFF_S):
                    base = BACKOFF_S[attempt]
                    await self._sleep(ra if ra is not None else base * random.uniform(0.8, 1.2))
                attempt += 1
            except openai.APIStatusError as e:  # 4xx other than 429: not retryable
                raise LLMUnavailable("upstream", detail=str(e)) from e
            except LLMUnavailable:
                raise
            except Exception as e:  # malformed stream etc. after tokens were sent
                raise LLMUnavailable("upstream", detail=f"{type(e).__name__}: {e}") from e
        assert last_error is not None
        raise last_error

    async def _one(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any],
        first_token_timeout: float,
    ) -> AsyncIterator[LLMDelta]:
        kwargs: dict[str, Any] = dict(
            model=model,
            messages=messages,
            stream=True,
            stream_options={"include_usage": True},
            **reasoning_args(model),
        )
        if tools:
            kwargs.update(tools=tools, tool_choice=tool_choice, parallel_tool_calls=False)

        loop = asyncio.get_running_loop()
        deadline = loop.time() + first_token_timeout

        async def until_deadline(aw: Awaitable[Any]) -> Any:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise _FirstTokenTimeout
            try:
                return await asyncio.wait_for(aw, remaining)
            except TimeoutError:
                raise _FirstTokenTimeout from None

        stream = await until_deadline(self._client.chat.completions.create(**kwargs))
        it = stream.__aiter__()
        got_token = False
        finish: str | None = None
        while True:
            try:
                chunk = await (it.__anext__() if got_token else until_deadline(it.__anext__()))
            except StopAsyncIteration:
                break
            if chunk.usage is not None:
                yield UsageDelta(usage=_usage(model, chunk.usage))
            for choice in chunk.choices:
                d = choice.delta
                if d.content:
                    got_token = True
                    yield TextDelta(text=d.content)
                for tc in d.tool_calls or []:
                    got_token = True
                    fn = tc.function
                    yield ToolCallDelta(
                        index=tc.index,
                        id=tc.id,
                        name=fn.name if fn else None,
                        args_fragment=(fn.arguments or "") if fn else "",
                    )
                if choice.finish_reason:
                    finish = choice.finish_reason
        if finish is None and got_token:
            # The connection closed mid-answer: treat as a failure, never as a complete reply.
            raise RuntimeError("stream ended without finish_reason (truncated)")
        yield Done(finish_reason=finish, model=model)

    async def complete_json(
        self, messages: list[dict[str, Any]], schema: type[T], *, timeout_s: float, model: str | None = None
    ) -> tuple[T, Usage]:
        """Small structured call (G1 intent, G3 grounding). One attempt with a hard timeout."""
        m = model or self.model
        kwargs: dict[str, Any] = dict(
            model=m,
            messages=messages,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "strict": True,
                    "schema": to_strict_json_schema(schema),
                },
            },
            **reasoning_args(m),
        )
        resp = await asyncio.wait_for(self._client.chat.completions.create(**kwargs), timeout_s)
        content = resp.choices[0].message.content or "{}"
        usage = _usage(m, resp.usage) if resp.usage else Usage(model=m)
        return schema.model_validate_json(content), usage
