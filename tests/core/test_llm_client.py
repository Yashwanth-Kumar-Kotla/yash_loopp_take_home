"""LLM client resilience, tested against a fake OpenAI HTTP server (httpx.MockTransport)."""

import asyncio
import json
from collections.abc import Awaitable, Callable

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import BaseModel

from core.chaos import ChaosFlags
from core.llm.client import Done, LLMClient, LLMUnavailable, TextDelta, ToolCallDelta, UsageDelta

Handler = Callable[[httpx.Request], Awaitable[httpx.Response]]


def sse(*chunks: dict[str, object]) -> httpx.Response:
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


def chunk(delta: dict[str, object], finish: str | None = None, model: str = "m") -> dict[str, object]:
    return {
        "id": "c",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def usage_chunk(p: int, c: int, cached: int = 0) -> dict[str, object]:
    return {
        "id": "c",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [],
        "usage": {
            "prompt_tokens": p,
            "completion_tokens": c,
            "total_tokens": p + c,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
    }


TEXT_REPLY = [
    chunk({"role": "assistant"}),
    chunk({"content": "Hel"}),
    chunk({"content": "lo"}),
    chunk({}, "stop"),
    usage_chunk(100, 2, 40),
]


class Recorder:
    def __init__(self, responses: list[Callable[[], Awaitable[httpx.Response]]]) -> None:
        self.responses = responses
        self.models: list[str] = []
        self.bodies: list[dict[str, object]] = []

    async def __call__(self, req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        self.models.append(body["model"])
        self.bodies.append(body)
        return await self.responses[min(len(self.models) - 1, len(self.responses) - 1)]()


def ok(*chunks: dict[str, object]) -> Callable[[], Awaitable[httpx.Response]]:
    async def f() -> httpx.Response:
        return sse(*chunks)

    return f


def status(code: int, retry_after: str | None = None) -> Callable[[], Awaitable[httpx.Response]]:
    async def f() -> httpx.Response:
        headers = {"retry-after": retry_after} if retry_after else {}
        return httpx.Response(code, headers=headers, json={"error": {"message": "x", "type": "x"}})

    return f


def hang() -> Callable[[], Awaitable[httpx.Response]]:
    async def f() -> httpx.Response:
        await asyncio.sleep(5)
        return sse(*TEXT_REPLY)

    return f


def make(rec: Recorder) -> tuple[LLMClient, list[float]]:
    sleeps: list[float] = []

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)

    oa = AsyncOpenAI(
        api_key="test",
        max_retries=0,
        base_url="http://fake/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(rec)),
    )
    return LLMClient(oa, model="gpt-5.4-mini", fallback_model="gpt-4.1-mini", sleep=fake_sleep), sleeps


async def drain(client: LLMClient, **kw: object) -> list[object]:
    return [
        d
        async for d in client.stream(
            [{"role": "user", "content": "hi"}], None, first_token_timeout=kw.pop("timeout", 1.0), **kw
        )
    ]  # type: ignore[arg-type]


async def test_streams_text_and_usage() -> None:
    rec = Recorder([ok(*TEXT_REPLY)])
    client, _ = make(rec)
    out = await drain(client)
    assert "".join(d.text for d in out if isinstance(d, TextDelta)) == "Hello"
    usage = next(d.usage for d in out if isinstance(d, UsageDelta))
    assert (usage.input_tokens, usage.output_tokens, usage.cached_tokens) == (100, 2, 40)
    assert usage.model == "gpt-5.4-mini"
    done = next(d for d in out if isinstance(d, Done))
    assert done.finish_reason == "stop" and done.model == "gpt-5.4-mini"
    assert rec.bodies[0]["reasoning_effort"] == "none"
    assert rec.bodies[0]["stream_options"] == {"include_usage": True}


async def test_tool_call_fragments_stream() -> None:
    rec = Recorder(
        [
            ok(
                chunk(
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "verify_customer", "arguments": ""},
                            }
                        ],
                    }
                ),
                chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"email":'}}]}),
                chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"a@b.co","pin":"1111"}'}}]}),
                chunk({}, "tool_calls"),
                usage_chunk(10, 5),
            )
        ]
    )
    client, _ = make(rec)
    out = [
        d
        async for d in client.stream(
            [{"role": "user", "content": "hi"}],
            [{"type": "function", "function": {"name": "verify_customer"}}],
            first_token_timeout=1.0,
        )
    ]
    frags = [d for d in out if isinstance(d, ToolCallDelta)]
    assert frags[0].id == "call_1" and frags[0].name == "verify_customer"
    assert "".join(f.args_fragment for f in frags) == '{"email":"a@b.co","pin":"1111"}'
    assert rec.bodies[0]["parallel_tool_calls"] is False


async def test_429_then_success_retries() -> None:
    rec = Recorder([status(429, "0.4"), ok(*TEXT_REPLY)])
    client, sleeps = make(rec)
    out = await drain(client)
    assert rec.models == ["gpt-5.4-mini", "gpt-5.4-mini"]
    assert sleeps == [0.4]  # honors retry-after
    assert any(isinstance(d, TextDelta) for d in out)


async def test_repeated_429_switches_to_fallback() -> None:
    rec = Recorder([status(429), status(429), status(429), ok(*TEXT_REPLY)])
    client, sleeps = make(rec)
    await drain(client)
    assert rec.models == ["gpt-5.4-mini"] * 3 + ["gpt-4.1-mini"]
    assert 0.4 <= sleeps[0] <= 0.6 and 1.2 <= sleeps[1] <= 1.8  # 0.5s, 1.5s ±20% jitter


async def test_timeout_switches_to_fallback() -> None:
    rec = Recorder([hang(), ok(*TEXT_REPLY)])
    client, _ = make(rec)
    out = await drain(client, timeout=0.2)
    assert rec.models == ["gpt-5.4-mini", "gpt-4.1-mini"]
    assert next(d for d in out if isinstance(d, Done)).model == "gpt-4.1-mini"
    assert "reasoning_effort" not in rec.bodies[1]  # non-reasoning fallback model


async def test_timeout_on_both_raises_unavailable_timeout() -> None:
    rec = Recorder([hang(), hang()])
    client, _ = make(rec)
    with pytest.raises(LLMUnavailable) as e:
        await drain(client, timeout=0.2)
    assert e.value.kind == "timeout"


async def test_chaos_llm_timeout_raises_unavailable_timeout() -> None:
    client, _ = make(Recorder([ok(*TEXT_REPLY)]))
    with pytest.raises(LLMUnavailable) as e:
        await drain(client, chaos=ChaosFlags(llm_timeout_next=True))
    assert e.value.kind == "timeout"


async def test_chaos_rate_limit_raises_rate_limited_with_retry_after() -> None:
    client, _ = make(Recorder([ok(*TEXT_REPLY)]))
    with pytest.raises(LLMUnavailable) as e:
        await drain(client, chaos=ChaosFlags(rate_limit_next=True))
    assert e.value.kind == "rate_limited" and e.value.retry_after == 2.0


async def test_no_retry_after_first_token() -> None:
    async def broken() -> httpx.Response:
        body = f"data: {json.dumps(chunk({'content': 'Hel'}))}\n\ndata: {{not json"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())

    rec = Recorder([broken, ok(*TEXT_REPLY)])
    client, _ = make(rec)
    got: list[object] = []
    with pytest.raises(LLMUnavailable) as e:
        async for d in client.stream([{"role": "user", "content": "hi"}], None, first_token_timeout=1.0):
            got.append(d)
    assert e.value.kind == "upstream"
    assert len(rec.models) == 1  # never re-sent after text reached the user
    assert any(isinstance(d, TextDelta) for d in got)


async def test_500_is_retried() -> None:
    rec = Recorder([status(500), ok(*TEXT_REPLY)])
    client, _ = make(rec)
    await drain(client)
    assert len(rec.models) == 2


class Intent(BaseModel):
    intent: str


async def test_complete_json_parses_schema_and_reports_usage() -> None:
    async def reply() -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-5.4-nano",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"intent": "out_of_scope"}'},
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55},
            },
        )

    rec = Recorder([reply])
    client, _ = make(rec)
    value, usage = await client.complete_json(
        [{"role": "user", "content": "weather?"}], Intent, timeout_s=1.0, model="gpt-5.4-nano"
    )
    assert value.intent == "out_of_scope"
    assert usage.input_tokens == 50 and usage.model == "gpt-5.4-nano"
    assert rec.bodies[0]["response_format"]["type"] == "json_schema"  # type: ignore[index]


async def test_connection_drop_mid_stream_raises_upstream() -> None:
    async def body():  # type: ignore[no-untyped-def]
        yield f"data: {json.dumps(chunk({'content': 'Hel'}))}\n\n".encode()
        raise httpx.ReadError("connection reset")

    async def dropping() -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body())

    rec = Recorder([dropping, ok(*TEXT_REPLY)])
    client, _ = make(rec)
    with pytest.raises(LLMUnavailable) as e:
        await drain(client)
    assert e.value.kind == "upstream" and len(rec.models) == 1


def test_sampling_args_per_model() -> None:
    from core.llm.client import TEMPERATURE, reasoning_args

    assert reasoning_args("gpt-5.4-mini") == {"reasoning_effort": "none", "temperature": TEMPERATURE}
    assert reasoning_args("gpt-4.1-mini") == {"temperature": TEMPERATURE}
    assert reasoning_args("gpt-5-mini") == {"reasoning_effort": "minimal"}  # rejects temperature
