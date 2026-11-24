"""Benchmark time-to-first-token and tool-call correctness for candidate chat models.

Usage:  uv run python scripts/bench_ttft.py gpt-4.1-mini gpt-4o-mini [--n 20]
Writes nothing; paste the printed table into docs/bench.md.
"""

import argparse
import asyncio
import json
import statistics
import time

from openai import AsyncOpenAI

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "verify_customer",
            "description": "Verify a customer's identity with email and 4-digit PIN.",
            "parameters": {
                "type": "object",
                "properties": {"email": {"type": "string"}, "pin": {"type": "string"}},
                "required": ["email", "pin"],
            },
        },
    }
]
MESSAGES = [
    {"role": "system", "content": "You are a support agent. Verify identity before account questions."},
    {"role": "user", "content": "Hi, I'm pro.priya@example.com, pin 2222. What's my plan?"},
]


def extra_args(model: str) -> dict[str, object]:
    # Reasoning models: ask for the lowest reasoning effort to keep TTFT low.
    if model.startswith("gpt-5"):
        effort = "none" if model.startswith(("gpt-5.1", "gpt-5.2", "gpt-5.4", "gpt-5.5")) else "minimal"
        return {"reasoning_effort": effort}
    return {}


async def one(client: AsyncOpenAI, model: str) -> tuple[float, bool]:
    t0 = time.perf_counter()
    ttft: float | None = None
    name, args = "", ""
    stream = await client.chat.completions.create(
        model=model,
        messages=MESSAGES,
        tools=TOOLS,
        parallel_tool_calls=False,
        stream=True,  # type: ignore[arg-type]
        **extra_args(model),  # type: ignore[arg-type]
    )
    async for chunk in stream:
        if not chunk.choices:
            continue
        d = chunk.choices[0].delta
        if ttft is None and (d.content or d.tool_calls):
            ttft = time.perf_counter() - t0
        for tc in d.tool_calls or []:
            name += tc.function.name or "" if tc.function else ""
            args += tc.function.arguments or "" if tc.function else ""
    try:
        parsed = json.loads(args or "{}")
        ok = name == "verify_customer" and parsed.get("pin") == "2222"
    except json.JSONDecodeError:
        ok = False
    return (ttft or float("nan")) * 1000, ok


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--n", type=int, default=20)
    a = p.parse_args()
    client = AsyncOpenAI()
    print("| model | p50 TTFT ms | p95 TTFT ms | tool-call correct |")
    print("|---|---|---|---|")
    for model in a.models:
        results = [await one(client, model) for _ in range(a.n)]
        ttfts = sorted(r[0] for r in results)
        p95 = ttfts[max(0, int(len(ttfts) * 0.95) - 1)]
        correct = sum(r[1] for r in results)
        print(f"| {model} | {statistics.median(ttfts):.0f} | {p95:.0f} | {correct}/{a.n} |")


if __name__ == "__main__":
    asyncio.run(main())
