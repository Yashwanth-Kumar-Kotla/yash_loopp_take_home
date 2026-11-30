"""Latency per component, from the server's own spans (so the caller's network doesn't skew it).

Runs the e2e scenarios against a RUNNING API (real models), then reads every span of those sessions from
/traces and reports p50 / p95 per component. Voice components (speech-to-text, end of turn, text-to-speech)
come from the spans of real voice calls: pass their session ids with --voice.

    uv run python scripts/latency_probe.py --api https://… [--rounds 2] [--voice SESSION_ID ...]
"""

import argparse
import asyncio
import json
import statistics
import sys
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2e_smoke import SCENARIOS  # noqa: E402


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


async def post(c: httpx.AsyncClient, path: str) -> httpx.Response:
    """Retries the caller's flaky network (the server side is what's being measured)."""
    for attempt in range(5):
        try:
            return await c.post(path)
        except httpx.TransportError:
            if attempt == 4:
                raise
            await asyncio.sleep(2)
    raise AssertionError("unreachable")


async def run_scenarios(c: httpx.AsyncClient, rounds: int) -> list[str]:
    sids = []
    for _ in range(rounds):
        await post(c, "/demo/reset")
        for turns in SCENARIOS.values():
            await post(c, "/demo/reset")
            sid = (await post(c, "/sessions")).json()["session_id"]
            sids.append(sid)
            for text in turns:
                body = {"session_id": sid, "turn_id": str(uuid.uuid4()), "text": text}
                try:
                    async with c.stream("POST", "/chat", json=body, timeout=90) as r:
                        async for _ in r.aiter_lines():
                            pass
                except httpx.TransportError as e:  # the caller's network; the server still records its spans
                    print(f"(client network error, turn skipped: {type(e).__name__})", file=sys.stderr)
    await post(c, "/demo/reset")
    return sids


async def spans_of(c: httpx.AsyncClient, sid: str) -> list[dict[str, Any]]:
    out = []
    async with c.stream("GET", f"/traces/{sid}?follow=false", timeout=60) as r:
        async for line in r.aiter_lines():
            if line.startswith("data:"):
                span = json.loads(line[5:]).get("span")
                if span:
                    out.append(span)
    return out


def components(spans: list[dict[str, Any]]) -> dict[str, list[float]]:
    m: dict[str, list[float]] = defaultdict(list)
    for s in spans:
        a, kind, name, ms = s["attrs"], s["kind"], s["name"], float(s["duration_ms"])
        if kind == "turn":
            if a.get("ttft_ms") is not None:
                m["turn: first token"].append(float(a["ttft_ms"]))
            m["turn: whole reply"].append(ms)
        elif kind == "guard" and name == "G1" and a.get("source") == "fast":
            m["intent: fast classifier (local)"].append(ms)
        elif kind == "guard" and name == "G1" and not a.get("rule"):
            m["G1 scope check (gpt-4.1-mini)"].append(ms)
        elif kind == "guard" and name == "G3":
            m["G3 grounding check"].append(ms)
        elif kind == "llm" and ms > 50:  # a prefetched step that was already done shows ~0 ms
            if a.get("ttft_ms"):
                m["model step: first token (gpt-5.4-mini)"].append(float(a["ttft_ms"]))
            m["model step: whole step"].append(ms)
        elif kind == "tool" and name == "search_policies" and not a.get("speculative"):
            m["search (embed + hybrid SQL)"].append(ms)
        elif kind == "tool" and name != "search_policies":
            m["other tools (DB)"].append(ms)
        elif kind == "eou":
            m["voice: end of turn"].append(float(a.get("end_of_utterance_delay_ms", ms)))
            if a.get("transcription_delay_ms") is not None:
                m["voice: speech-to-text final"].append(float(a["transcription_delay_ms"]))
        elif kind == "tts" and a.get("ttfb_ms") is not None:
            m["voice: text-to-speech first audio"].append(float(a["ttfb_ms"]))
    return m


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--api", default="http://localhost:8000")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--voice", nargs="*", default=[])
    a = p.parse_args()
    async with httpx.AsyncClient(base_url=a.api, timeout=60) as c:
        sids = await run_scenarios(c, a.rounds)
        merged: dict[str, list[float]] = defaultdict(list)
        for sid in [*sids, *a.voice]:
            for _ in range(3):
                try:
                    found = components(await spans_of(c, sid))
                    break
                except httpx.TransportError:
                    await asyncio.sleep(2)
            else:
                continue
            for k, v in found.items():
                merged[k].extend(v)
    print("| component | n | p50 ms | p95 ms |\n|---|---|---|---|")
    for k in sorted(merged, key=lambda k: (k.startswith("voice"), not k.startswith("turn"), k)):
        v = merged[k]
        print(f"| {k} | {len(v)} | {statistics.median(v):.0f} | {pct(v, 0.95):.0f} |")


if __name__ == "__main__":
    asyncio.run(main())
