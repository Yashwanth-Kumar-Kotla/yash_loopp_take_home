"""Performance report from the trace store: where time and money went, per stage and per turn.

    uv run python scripts/perf_report.py                 # last 60 minutes, all sessions
    uv run python scripts/perf_report.py --minutes 15    # a shorter window
    uv run python scripts/perf_report.py --session <id>  # one conversation

Reads the `spans` and `messages` tables (the same data the observability drawer will show).
"""

import argparse
import asyncio
from typing import Any

from core.config.settings import get_settings
from core.db.pool import create_pool

STAGES = [
    ("end of turn (voice)", "kind = 'eou'", "duration_ms"),
    ("speech-to-text delay (voice)", "kind = 'eou'", "(attrs->>'transcription_delay_ms')::float"),
    ("scope check G1", "kind = 'guard' AND name = 'G1'", "duration_ms"),
    ("model step", "kind = 'llm' AND duration_ms > 50", "duration_ms"),
    ("knowledge search", "kind = 'tool' AND name = 'search_policies'", "duration_ms"),
    ("other tools", "kind = 'tool' AND name <> 'search_policies'", "duration_ms"),
    ("grounding check G3", "kind = 'guard' AND name = 'G3'", "duration_ms"),
    ("speech first byte (voice)", "kind = 'tts'", "(attrs->>'ttfb_ms')::float"),
    ("whole turn (server)", "kind = 'turn'", "duration_ms"),
]


def table(rows: list[tuple[Any, ...]], head: tuple[str, ...]) -> None:
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join("" if v is None else str(v) for v in r) + " |")


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=int, default=60)
    p.add_argument("--session", default="")
    a = p.parse_args()
    pool = await create_pool(get_settings().database_url)
    scope = (
        ("session_id = $1::uuid", a.session)
        if a.session
        else ("started_at > now() - make_interval(mins => $1)", a.minutes)
    )

    print(f"# Performance report ({'session ' + a.session if a.session else f'last {a.minutes} min'})\n")
    print("## Latency per stage (ms)\n")
    rows = []
    for label, where, expr in STAGES:
        r = await pool.fetchrow(
            f"""SELECT count(*) n,
                       round(percentile_cont(0.5) within group (order by {expr})::numeric) p50,
                       round(percentile_cont(0.95) within group (order by {expr})::numeric) p95,
                       round(max({expr})::numeric) mx
                FROM spans WHERE {where} AND {scope[0]}""",
            scope[1],
        )
        if r["n"]:
            rows.append((label, r["n"], r["p50"], r["p95"], r["mx"]))
    table(rows, ("stage", "count", "p50", "p95", "max"))

    print("\n## Slowest turns\n")
    slow = await pool.fetch(
        f"""SELECT s.trace_id, round(s.duration_ms::numeric) ms,
                   (SELECT count(*) FROM spans x WHERE x.trace_id = s.trace_id AND x.kind = 'llm') steps,
                   (SELECT string_agg(x.name, ' → ' ORDER BY x.seq) FROM spans x
                     WHERE x.trace_id = s.trace_id AND x.kind = 'tool') tools,
                   (SELECT left(m.content, 60) FROM messages m
                     WHERE m.turn_id::text = s.trace_id AND m.role = 'user' LIMIT 1) said
            FROM spans s WHERE s.kind = 'turn' AND {
            scope[0].replace("started_at", "s.started_at").replace("session_id", "s.session_id")
        }
            ORDER BY s.duration_ms DESC LIMIT 8""",
        scope[1],
    )
    table(
        [(r["ms"], r["steps"], r["tools"] or "-", r["said"] or "") for r in slow],
        ("server ms", "model steps", "tools", "customer said"),
    )

    print("\n## Cost and tokens\n")
    tok = await pool.fetchrow(
        f"""SELECT coalesce(sum((attrs->>'input_tokens')::int),0) inp,
                   coalesce(sum((attrs->>'cached_tokens')::int),0) cached,
                   coalesce(sum((attrs->>'output_tokens')::int),0) out
            FROM spans WHERE kind = 'llm' AND {scope[0]}""",
        scope[1],
    )
    voice = await pool.fetchval(
        f"""SELECT coalesce(round(sum((attrs->>'cost_usd')::float)::numeric, 5), 0)
            FROM spans WHERE kind IN ('stt','tts') AND {scope[0]}""",
        scope[1],
    )
    turns = await pool.fetchval(f"SELECT count(*) FROM spans WHERE kind = 'turn' AND {scope[0]}", scope[1])
    pct = round(100 * tok["cached"] / tok["inp"], 1) if tok["inp"] else 0
    print(
        f"- turns: **{turns}**  ·  model input tokens: {tok['inp']} ({pct}% served from cache)  ·  "
        f"output tokens: {tok['out']}"
    )
    print(f"- voice (speech-to-text + text-to-speech) estimated cost: **${voice}**")

    print("\n## Guard decisions\n")
    g = await pool.fetch(
        f"""SELECT name, coalesce(attrs->>'intent', attrs->>'supported', '-') decision, count(*) n
            FROM spans WHERE kind = 'guard' AND {scope[0]} GROUP BY 1, 2 ORDER BY 1, 3 DESC""",
        scope[1],
    )
    table([(r["name"], r["decision"], r["n"]) for r in g], ("guard", "decision", "count"))

    print("\n## Tool outcomes that weren't ok\n")
    bad = await pool.fetch(
        f"""SELECT name, attrs->>'error_code' code, count(*) n FROM spans
            WHERE kind = 'tool' AND attrs->>'ok' = 'false' AND {scope[0]} GROUP BY 1, 2 ORDER BY 3 DESC""",
        scope[1],
    )
    table([(r["name"], r["code"], r["n"]) for r in bad] or [("-", "none", 0)], ("tool", "code", "count"))

    interrupted = await pool.fetchval(
        "SELECT count(*) FROM messages WHERE interrupted AND " + scope[0].replace("started_at", "created_at"),
        scope[1],
    )
    print(f"\n- voice replies interrupted by the customer (barge-in): **{interrupted}**")
    await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
