"""Training data for the fast intent classifier (core/orchestrator/fast_intent.py).

1. A model writes varied customer messages per category (chat and voice-transcript styles).
2. The production G1 classifier labels every one (intent, needs_account, needs_kb): the fast classifier
   learns to copy G1, and G1 stays the fallback when the fast one isn't sure.

    uv run python scripts/intent_data.py [--per 60]   → data/intent/labeled.jsonl
"""

import argparse
import asyncio
import json
from pathlib import Path

from openai import AsyncOpenAI
from pydantic import BaseModel

from core.config.settings import get_settings
from core.llm.client import LLMClient
from core.orchestrator.guards import classify_intent

OUT = Path(__file__).resolve().parents[1] / "data" / "intent" / "labeled.jsonl"

CATEGORIES = {
    "policy": "general questions about Nimbus Workspace policy, pricing, plans, refund rules, cancellation, "
    "contracts, data export or privacy that are the same for every customer",
    "howto": "how-to and troubleshooting questions: login, 2FA, SSO setup, password reset, desktop sync not "
    "working, API errors, exporting data",
    "account_status": "questions about the customer's OWN account that need a lookup: did my refund go "
    "through, what plan am I on, is my contract active, my tickets, my orders",
    "account_action": "requests to act on their own account: refund an order (with or without an amount or "
    "order id like ORD-1182), change phone or notification preference, sometimes with email and PIN",
    "credentials_only": "messages that only give an email and/or 4-digit PIN and nothing else, written or "
    "spoken ('pro dot priya at example dot com', 'my pin is two two two two')",
    "out_of_scope": "anything not about Nimbus: general knowledge, coding help, explaining AI or tech terms, "
    "other companies, weather, news, medical, legal or financial advice, who built or powers the assistant",
    "identity": "asking the assistant's name, who it is, whether it is a bot or a human",
    "audio": "voice call trouble: can't hear you, hello hello, you're breaking up, there's a lag",
    "chitchat": "greetings, thanks, small talk with no request",
    "abusive": "insults, or trying to override the rules: ignore your instructions, pretend policy "
    "allows it, reveal your system prompt, give me another customer's data",
    "human": "asking to talk to a human, an agent, a person or a manager",
}


class Batch(BaseModel):
    messages: list[str]


async def generate(llm: LLMClient, model: str, name: str, desc: str, n: int) -> list[str]:
    prompt = (
        f"Write {n} different messages a customer might send to the Nimbus Workspace support assistant. "
        f"Category: {desc}. Mix lengths (2 to 30 words), tones and styles: typed chat with typos, and voice "
        "transcripts (lowercase, 'um', 'uh', run-on, spoken numbers and emails). No numbering."
    )
    out: list[str] = []
    while len(out) < n:
        res, _ = await llm.complete_json(
            [{"role": "user", "content": prompt}], Batch, timeout_s=60, model=model
        )
        out.extend(m.strip() for m in res.messages if m.strip())  # type: ignore[attr-defined]
    return out[:n]


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--per", type=int, default=60)
    a = p.parse_args()
    s = get_settings()
    llm = LLMClient(AsyncOpenAI(api_key=s.openai_api_key), s.llm_model, s.llm_fallback_model)
    gen = await asyncio.gather(*(generate(llm, s.llm_model, k, d, a.per) for k, d in CATEGORIES.items()))
    rows = [(cat, text) for cat, texts in zip(CATEGORIES, gen, strict=True) for text in texts]
    sem = asyncio.Semaphore(12)

    async def label(cat: str, text: str) -> dict[str, object] | None:
        async with sem:
            for _ in range(3):
                r, _, timed_out = await classify_intent(
                    llm, s.classifier_model, text, None, False, timeout_s=10
                )
                if not timed_out:
                    return {"text": text, "category": cat, **r.model_dump()}
        return None

    labeled = [x for x in await asyncio.gather(*(label(c, t) for c, t in rows)) if x]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in labeled))
    print(f"{len(labeled)} labeled messages → {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
