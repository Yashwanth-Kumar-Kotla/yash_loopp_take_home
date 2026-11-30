"""G1 (scope/intent), G3 (grounding) and G4 (citations): the model-based and text guards.
G2 lives in core.rag.confidence, G5 in core.tools.gate."""

import asyncio
import re
from typing import Any, Literal, Protocol

from pydantic import BaseModel

from core.orchestrator import prompts
from core.pricing import Usage

Intent = Literal[
    "in_scope",
    "out_of_scope",
    "chitchat",
    "abusive",
    "human_request",
    "affirm",
    "deny",
    "assistant_identity",
    "audio_issue",
]
G1_TIMEOUT_S = 1.5
G3_TIMEOUT_S = 3.0
_CITE = re.compile(r"\[c(\d+)\]")


class IntentResult(BaseModel):
    intent: Intent
    needs_account: bool  # answering requires THIS customer's live account data (orders, refunds, plan…)
    needs_kb: bool  # answering states Nimbus policy / how-to facts → must come from search_policies


class GroundingResult(BaseModel):
    supported: bool
    unsupported_claims: list[str]


class Summary(BaseModel):
    summary: str


class JsonLLM(Protocol):
    async def complete_json(
        self, messages: list[dict[str, Any]], schema: type[Any], *, timeout_s: float, model: str | None = None
    ) -> tuple[Any, Usage]: ...


# Plain answers to a pending yes/no question. A reply made ONLY of these words (at most 6) is decided by rule;
# anything else ("yes but only $50", "no wait, refund ORD-1101") goes to the classifier.
_YES = {"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "confirm", "confirmed", "correct", "absolutely"}
_NO = {"no", "nope", "nah", "cancel", "don't", "dont", "stop"}
_FILLER = {"please", "go", "ahead", "do", "it", "thanks", "thank", "you", "that's", "right", "sounds", "good"}
_YES_PHRASES = ("go ahead", "do it")  # "no, go ahead" and "don't do it" are mixed: they go to the classifier


def plain_yes_no(text: str) -> Literal["affirm", "deny"] | None:
    norm = " ".join(re.sub(r"[.,!?]", " ", text.lower().replace("\u2019", "'")).split())
    words = norm.split()
    if not words or len(words) > 6 or not set(words) <= _YES | _NO | _FILLER:
        return None
    yes = bool(set(words) & _YES) or any(p in norm for p in _YES_PHRASES)
    no = bool(set(words) & _NO)
    if yes == no:  # neither, or both
        return None
    return "affirm" if yes else "deny"


# A plain goodbye or thanks: answered at once with fixed copy (live call: "Bye, thank you." took ~1.7 s and
# the filler said "Let me check that." first). Only these words, at most 8 of them; anything more is a turn.
_CLOSING_WORDS = {
    "thanks",
    "thank",
    "you",
    "so",
    "much",
    "bye",
    "goodbye",
    "cheers",
    "ok",
    "okay",
    "great",
    "perfect",
    "awesome",
    "that's",
    "all",
    "have",
    "a",
    "good",
    "nice",
    "day",
    "night",
    "one",
    "appreciate",
    "it",
    "i",
    "really",
    "alright",
    "cool",
    "for",
    "your",
    "help",
    "the",
    "then",
}
_BYE = {"bye", "goodbye"}
_THANKS = {"thanks", "thank", "appreciate", "cheers"}
# Greetings and "how are you" (live call: "Hi, how are you?" got "One moment." and then a model reply).
_HELLO_WORDS = {
    "hi",
    "hello",
    "hey",
    "there",
    "good",
    "morning",
    "afternoon",
    "evening",
    "how",
    "are",
    "you",
    "doing",
    "today",
    "how's",
    "it",
    "going",
    "is",
    "everything",
    "ok",
    "okay",
    "so",
    "far",
    "and",
    "yo",
}
_HELLO = {"hi", "hello", "hey", "morning", "afternoon", "evening"}


def closing(text: str) -> Literal["bye", "thanks", "hello"] | None:
    """Small talk answered at once with fixed copy: a goodbye, a thanks, or a greeting."""
    words = re.sub(r"[.,!?]", " ", text.lower().replace("\u2019", "'")).split()
    if not words or len(words) > 8:
        return None
    if set(words) <= _CLOSING_WORDS:
        if set(words) & _BYE or ("that's" in words and "all" in words) or {"good", "day"} <= set(words):
            return "bye"
        if set(words) & _THANKS:
            return "thanks"
    if set(words) <= _HELLO_WORDS and (set(words) & _HELLO or {"how", "you"} <= set(words)):
        return "hello"
    return None


# Production: G1 p50 0.71 s, p95 1.50 s (= the timeout). The tail is single slow requests, so a second,
# identical request after HEDGE_AFTER_S usually answers first (standard request hedging). Costs one extra
# ~$0.0003 call on the slowest ~third of turns.
G1_HEDGE_AFTER_S = 0.8


async def classify_intent(
    llm: JsonLLM,
    model: str,
    user_text: str,
    last_assistant: str | None,
    awaiting_confirmation: bool,
    *,
    hedge_after_s: float = G1_HEDGE_AFTER_S,
    timeout_s: float = G1_TIMEOUT_S,
) -> tuple[IntentResult, Usage | None, bool]:
    """Returns (IntentResult, usage, timed_out). On timeout or error we fail OPEN to in_scope: the
    downstream guards (G2 bands, G3 grounding, G5 gate) still protect the answer, and a slow classifier
    must not block a real customer."""
    context = f"Assistant's last message: {last_assistant!r}\n" if last_assistant else ""
    if awaiting_confirmation:
        context += "The assistant is waiting for the customer to confirm a proposed action.\n"
    msgs = [
        {"role": "system", "content": prompts.G1_PROMPT},
        {"role": "user", "content": f"{context}Customer's latest message: {user_text!r}"},
    ]
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s

    def attempt(eager: bool = False) -> asyncio.Task[tuple[IntentResult, Usage]]:
        left = max(0.01, deadline - loop.time())
        coro = llm.complete_json(msgs, IntentResult, timeout_s=left, model=model)
        # eager: runs inline until it actually waits on the network, like a plain await
        return asyncio.Task(coro, loop=loop, eager_start=eager)

    tasks = [attempt(eager=True)]
    try:
        if not tasks[0].done():
            await asyncio.wait(tasks, timeout=hedge_after_s)
        if not tasks[0].done():
            tasks.append(attempt())  # hedge: whichever answers first wins
        while tasks:
            done = [t for t in tasks if t.done()]
            if not done:
                left = deadline - loop.time()
                if left <= 0:
                    break
                finished, _ = await asyncio.wait(tasks, timeout=left, return_when=asyncio.FIRST_COMPLETED)
                if not finished:
                    break
                done = list(finished)
            for t in done:
                tasks.remove(t)
                if not t.cancelled() and t.exception() is None:
                    result, usage = t.result()
                    return result, usage, False
    finally:
        for t in tasks:
            t.cancel()
    return IntentResult(intent="in_scope", needs_account=False, needs_kb=False), None, True


async def check_grounding(
    llm: JsonLLM, model: str, answer: str, chunks: list[dict[str, Any]]
) -> tuple[GroundingResult, Usage | None]:
    """Fail CLOSED: if the verifier errors or times out, the answer counts as unsupported (→ escalate)."""
    excerpts = "\n\n".join(f"[{c['cite']}] {c['heading']}\n{c['content']}" for c in chunks)
    msgs = [
        {"role": "system", "content": prompts.G3_PROMPT},
        {"role": "user", "content": f"Excerpts:\n{excerpts}\n\nAnswer to check:\n{answer}"},
    ]
    try:
        result, usage = await llm.complete_json(msgs, GroundingResult, timeout_s=G3_TIMEOUT_S, model=model)
        return result, usage
    except Exception as e:  # noqa: BLE001
        return GroundingResult(supported=False, unsupported_claims=[f"verifier unavailable: {e}"]), None


def cited_chunks(text: str, cite_map: dict[str, str]) -> list[tuple[str, str]]:
    """(tag, chunk_id) pairs in order of first use, keeping the tag the answer actually used."""
    seen: dict[str, str] = {}
    for n in _CITE.findall(text):
        tag = f"c{n}"
        if tag in cite_map and tag not in seen:
            seen[tag] = cite_map[tag]
    return list(seen.items())


def has_citation(text: str) -> bool:
    return bool(_CITE.search(text))


class LLMSummarizer:
    def __init__(self, llm: JsonLLM, model: str) -> None:
        self.llm, self.model = llm, model

    async def summarize(self, previous: str, transcript: str) -> str:
        msgs = [
            {"role": "system", "content": prompts.SUMMARY_PROMPT},
            {
                "role": "user",
                "content": f"Previous summary: {previous or '(none)'}\n\nNew messages:\n{transcript}",
            },
        ]
        result, _ = await self.llm.complete_json(msgs, Summary, timeout_s=5.0, model=self.model)
        return str(result.summary)
