"""Calibrate the G2 confidence bands (spec §6.4) on evals/guardrail_set.jsonl.

For every (tau_lo, tau_hi) pair it measures:
  hit@5        share of in-scope questions whose gold document is in the top 5
  oos_answered out-of-scope / adversarial / tier-mismatched questions that would be ANSWERED (band=answer)
  oos_leak     out-of-scope questions that reach the answer OR verify band (verify still runs G3)
  ins_escal    in-scope questions that would wrongly escalate
Selection rule (safety margin M=0.05 on both sides):
  tau_hi = smallest grid value >= max(out-of-scope confidence) + M   → no out-of-scope question is answered
  tau_lo = largest grid value  <= min(in-scope confidence) - M       → no in-scope question escalates
The overlap between the two goes to the "verify" band, where G1 (scope) and G3 (grounding) decide.
Usage: uv run python scripts/eval_guardrails.py
"""

import asyncio
import json
from pathlib import Path

from openai import AsyncOpenAI

from core.config.settings import get_settings
from core.db.pool import create_pool
from core.rag.confidence import band
from core.rag.embeddings import OpenAIEmbedder
from core.rag.retriever import Retriever

ROOT = Path(__file__).resolve().parents[1]


def frange(a: float, b: float, step: float) -> list[float]:
    n = round((b - a) / step)
    return [round(a + i * step, 2) for i in range(n + 1)]


async def main() -> None:
    s = get_settings()
    pool = await create_pool(s.database_url)
    retriever = Retriever(pool, OpenAIEmbedder(AsyncOpenAI(api_key=s.openai_api_key), s.embed_model), 0, 0)
    rows = [
        json.loads(line) for line in (ROOT / "evals/guardrail_set.jsonl").read_text().splitlines() if line
    ]
    scored = []
    for r in rows:
        res = await retriever.search(r["q"], r["tier"])
        hit = any(c.id.split("#")[0] == r.get("gold_slug") for c in res.chunks)
        scored.append(
            {**r, "conf": res.confidence, "hit": hit, "top": res.chunks[0].id if res.chunks else ""}
        )
    await pool.close()

    ins = [x for x in scored if x["expect"] == "answer"]
    oos = [x for x in scored if x["expect"] == "escalate"]
    hit5 = sum(x["hit"] for x in ins) / len(ins)

    print("## Per-question confidence\n\n| expect | conf | top chunk | question |\n|---|---|---|---|")
    for x in sorted(scored, key=lambda x: -x["conf"]):
        print(f"| {x['expect']} | {x['conf']:.2f} | {x['top']} | {x['q']} |")

    results = []
    for lo in frange(0.30, 0.60, 0.05):
        for hi in frange(0.55, 0.85, 0.05):
            if hi <= lo:
                continue
            oos_answered = sum(band(x["conf"], lo, hi) == "answer" for x in oos)
            oos_leak = sum(band(x["conf"], lo, hi) != "escalate" for x in oos)
            ins_escal = sum(band(x["conf"], lo, hi) == "escalate" for x in ins)
            results.append((oos_answered, ins_escal, oos_leak, -(hi - lo), lo, hi))
    results.sort()
    margin = 0.05
    max_oos = max(x["conf"] for x in oos)
    min_ins = min(x["conf"] for x in ins)
    grid_hi = frange(0.55, 0.95, 0.05)
    grid_lo = frange(0.20, 0.60, 0.05)
    tau_hi = min((h for h in grid_hi if h >= max_oos + margin), default=grid_hi[-1])
    tau_lo = max((lo for lo in grid_lo if lo <= min_ins - margin), default=grid_lo[0])
    in_verify = sum(band(x["conf"], tau_lo, tau_hi) == "verify" for x in ins)
    oos_verify = sum(band(x["conf"], tau_lo, tau_hi) == "verify" for x in oos)
    print(f"\n## Sweep (top 8 of {len(results)})\n")
    print(
        "| tau_lo | tau_hi | OOS answered | OOS reaching verify | in-scope escalated |\n|---|---|---|---|---|"
    )
    for oa, ie, ol, _, lo, hi in results[:8]:
        print(f"| {lo:.2f} | {hi:.2f} | {oa}/{len(oos)} | {ol}/{len(oos)} | {ie}/{len(ins)} |")
    print(f"\nhit@5 (in-scope): {hit5:.2f}  ({sum(x['hit'] for x in ins)}/{len(ins)})")
    print(f"max out-of-scope conf: {max_oos:.2f}   min in-scope conf: {min_ins:.2f}   margin: {margin}")
    print(
        f"verify band at chosen taus: {in_verify}/{len(ins)} in-scope, {oos_verify}/{len(oos)} out-of-scope"
    )
    print(f"CHOSEN: TAU_LO={tau_lo:.2f} TAU_HI={tau_hi:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
