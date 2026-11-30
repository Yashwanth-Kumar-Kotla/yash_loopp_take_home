"""run_turn: one customer turn → a stream of AgentEvents (spec §7). Shared by chat and voice.

G1 intent (fast classifier, BEFORE any retrieval or tool)
  ├─ out_of_scope / abusive → fixed decline copy. No tools, no retrieval, no ticket.
  ├─ human_request          → escalation ticket (customer_request)
  ├─ affirm + pending action → execute it (confirmed=True)
  └─ in_scope / chitchat    → bounded tool loop (≤6 steps; chitchat gets no tools)
        every tool call → registry.execute (G5 gate inside)
        search_policies → G2 band: escalate → ticket (low_confidence) │ verify → G3 before answering
        policy block    → model explains; the system stores an escalation OFFER (ticket only if accepted)
        3 failed PINs   → ticket (locked_out)
  final answer → G4 citations (chat) → stream tokens → persist → turn_end (usage, cost, latency)
"""

import asyncio
import json
import re
import time
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import asyncpg

from core.chaos import ChaosFlags
from core.config.rules import PolicyRules
from core.llm.client import Done, LLMUnavailable, TextDelta, ToolCallDelta, UsageDelta
from core.memory.store import WINDOW, MemoryStore, StoredMessage, Summarizer
from core.orchestrator import prompts
from core.orchestrator.events import (
    AgentEvent,
    CitationEvent,
    ErrorEvent,
    EscalatedEvent,
    GuardEvent,
    SpanEvent,
    StatusEvent,
    TokenEvent,
    ToolEndEvent,
    ToolStartEvent,
    TurnEndEvent,
)
from core.orchestrator.fast_intent import FastIntent, decide
from core.orchestrator.guards import (
    IntentResult,
    check_grounding,
    cited_chunks,
    classify_intent,
    has_citation,
    plain_yes_no,
)
from core.orchestrator.speech import spoken_dollars, spoken_order_id
from core.pricing import Pricing, Usage, cost_usd
from core.rag.retriever import Retriever
from core.tools.gate import latest_pin, missing_credentials, to_cents
from core.tools.registry import REGISTRY, ToolContext, execute, openai_tools
from core.tools.schemas import PendingAction, SessionFacts, ToolResult
from core.tracing.redact import redact
from core.tracing.tracer import Span, SpanSink, Tracer, queue_sink

Mode = Literal["text", "voice"]
MAX_STEPS = 6
FIRST_TOKEN_TIMEOUT_S = {"text": 8.0, "voice": 4.0}
TURN_TIMEOUT_S = {"text": 20.0, "voice": 12.0}
TOKEN_BUDGET = 60_000
POLICY_BLOCKS = frozenset(
    {"over_cap", "outside_window", "refund_frequency", "contract_inactive", "order_not_owned"}
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PIN = re.compile(r"\b(?:pin\s*(?:is|:)?\s*)?(?:\d{4}|\*{4})\b", re.IGNORECASE)
# A request to refund something of the customer's ("refund my last order", "refund $900 on ORD-2150")
_DOLLARS = re.compile(r"\$\s?(\d[\d,]*(?:\.\d{1,2})?)")


def _asked_cents(text: str) -> int | None:
    """The largest dollar amount the customer named ("refund $900 on ORD-2150" → 90000), if any."""
    amounts = [to_cents(m.replace(",", "")) for m in _DOLLARS.findall(text)]
    return max(amounts) if amounts else None


_REFUND_REQUEST = re.compile(r"\brefund\b.*\b(?:my|me|order|ORD-\d+)\b|\bORD-\d+\b.*\brefund\b", re.I)
NOT_GATE_CODES = frozenset({"verification_failed", "tool_failure", "invalid_args", "unknown_tool"})

# Strong references to fire-and-forget work (rolling summaries). asyncio only keeps weak references to
# tasks, so an unreferenced task can be garbage-collected mid-flight.
_BACKGROUND: set[asyncio.Task[Any]] = set()


def _spawn(coro: Any) -> None:
    task = asyncio.get_running_loop().create_task(coro)
    _BACKGROUND.add(task)
    task.add_done_callback(_BACKGROUND.discard)


def background_tasks() -> set[asyncio.Task[Any]]:
    return set(_BACKGROUND)


async def drain_background() -> None:
    """Await in-flight background work (tests, graceful shutdown)."""
    while _BACKGROUND:
        await asyncio.gather(*list(_BACKGROUND), return_exceptions=True)


class AgentLLM(Protocol):
    model: str
    fallback_model: str

    def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        first_token_timeout: float,
        model: str | None = None,
        chaos: ChaosFlags | None = None,
        tool_choice: str | dict[str, Any] = "auto",
    ) -> AsyncIterator[Any]: ...

    async def complete_json(
        self, messages: list[dict[str, Any]], schema: type[Any], *, timeout_s: float, model: str | None = None
    ) -> tuple[Any, Usage]: ...


@dataclass
class Deps:
    pool: asyncpg.Pool
    llm: AgentLLM
    store: MemoryStore
    retriever: Retriever
    rules: PolicyRules
    pricing: Pricing
    classifier_model: str
    tracer_sinks: list[SpanSink] = field(default_factory=list)
    summarizer: Summarizer | None = None
    parallel_g1: bool = True  # speculate the first model step while G1 classifies (latency, spec §8)
    # Local classifier for the clear cases (~1 ms); G1 decides the rest and shadows these. None: G1 only.
    fast_intent: "FastIntent | None" = None


@dataclass
class TurnContext:
    session_id: str
    turn_id: str
    mode: Mode
    preemptive: bool
    deps: Deps


async def run_turn(ctx: TurnContext, user_text: str) -> AsyncGenerator[AgentEvent, None]:
    # aclosing: when the caller closes us (voice barge-in, client gone), close the inner generator NOW,
    # so its cleanup (persisting facts, closing spans) runs immediately instead of at garbage collection.
    async with aclosing(_Turn(ctx, user_text).run()) as events:
        async for event in events:
            yield event


_END = object()


class _Prefetch:
    """Speculative first model step: pulls the stream into a buffer while G1 runs. Nothing it produces
    reaches the user, and no tool it asks for runs, until G1 has said the turn is in scope."""

    def __init__(self, stream: AsyncIterator[Any]) -> None:
        self._q: asyncio.Queue[Any] = asyncio.Queue()
        self._head: list[Any] = []
        self._task = asyncio.ensure_future(self._pump(stream))

    async def _pump(self, stream: AsyncIterator[Any]) -> None:
        try:
            async for item in stream:
                self._q.put_nowait(item)
        except asyncio.CancelledError:
            raise
        except BaseException as e:  # noqa: BLE001 - surfaced to the consumer in order
            self._q.put_nowait(e)
            return
        self._q.put_nowait(_END)

    async def first(self) -> Any:
        """Wait for the first item without consuming it (it is replayed by __aiter__)."""
        if not self._head:
            self._head.append(await self._q.get())
        return self._head[0]

    async def __aiter__(self) -> AsyncIterator[Any]:
        while True:
            item = self._head.pop(0) if self._head else await self._q.get()
            if item is _END:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    async def cancel(self) -> None:
        """Discard it without waiting. Phone call: closing a model stream that is still generating took
        0.5-0.7 s, and the turn sat idle for it. The close finishes in the background (drained on
        shutdown)."""
        self._task.cancel()
        _BACKGROUND.add(self._task)
        self._task.add_done_callback(_BACKGROUND.discard)


class _Turn:
    def __init__(self, ctx: TurnContext, user_text: str) -> None:
        self.ctx, self.d, self.text, self.mode = ctx, ctx.deps, user_text.strip(), ctx.mode
        self.t0 = time.perf_counter()
        self.spans: asyncio.Queue[Span] = asyncio.Queue()
        self.tracer = Tracer(ctx.session_id, ctx.turn_id, [*self.d.tracer_sinks, queue_sink(self.spans)])
        self.usages: list[Usage] = []
        self.ttft_ms: int | None = None
        self.final_text = ""
        self.failed = False
        self.history: list[StoredMessage] = []
        self.facts = SessionFacts()
        self.chaos = ChaosFlags()
        self.summary = ""
        self.cite_map: dict[str, str] = {}
        self.last_chunks: list[dict[str, Any]] = []
        self.searched = False
        self.needs_g3 = False
        self.escalate_reason: str | None = None
        self.ask_verify = False
        self.needs_account = False  # G1: answer requires live account data → lookup THIS turn is mandatory
        self.account_checked = False
        self.force_tool: str | None = None
        self.needs_kb = False  # G1: the answer states policy/how-to facts → a search this turn is mandatory
        self.kb_forced = False
        self._speculative: list[asyncio.Task[Any]] = []
        self.identity_locked = False
        self.missing_creds: list[str] = []  # verification refused: the customer hasn't given these yet
        self.verify_failed_left: int | None = None  # verification attempted and didn't match
        self.ticket_id: str | None = None
        self.request_text = user_text  # what a system search is about (a carried request after a read-back)
        self.last_char = ""  # last character streamed to the customer this turn

    # ------------------------------------------------------------------ lifecycle

    async def run(self) -> AsyncGenerator[AgentEvent, None]:
        store = self.d.store
        conv = await store.load(self.ctx.session_id)
        self.facts, self.chaos, self.summary = conv.facts, conv.chaos, conv.summary
        self.facts.turn_number += 1
        self.history = list(conv.messages)
        await self._persist(StoredMessage(role="user", mode=self.mode, content=self.text))

        completed = False
        try:
            preemptive = self.ctx.preemptive
            async with self.tracer.span("turn", "turn", mode=self.mode, preemptive=preemptive) as tspan:
                if await store.tokens_used(self.ctx.session_id) > TOKEN_BUDGET:
                    yield self._error("budget", retryable=False)
                else:
                    async with aclosing(self._route()) as routed:
                        async for ev in routed:
                            yield ev
                            for s in self._drain_spans():
                                yield s
                tspan.set(ttft_ms=self.ttft_ms)  # first word the customer saw: the drawer's "first token"
            for s in self._drain_spans():
                yield s
            completed = True
            yield await self._finalize()
        finally:
            for t in self._speculative:
                if not t.done():
                    t.cancel()
            if not completed:
                # Cancelled mid-turn (voice barge-in, or the chat client went away). Keep what already
                # happened: verification, pending confirmations and consumed chaos flags. Shielded so a
                # second cancellation can't interrupt the save.
                await asyncio.shield(self._save_interrupted())

    async def _save_interrupted(self) -> None:
        store, sid = self.d.store, self.ctx.session_id
        await store.save_facts(sid, self.facts)
        await store.clear_chaos_flags(sid, self.chaos.consumed)
        await store.finish_turn(
            self.ctx.turn_id, {"text": self.final_text, "interrupted": True}, status="interrupted"
        )

    async def _finalize(self) -> TurnEndEvent:
        store, sid = self.d.store, self.ctx.session_id
        await store.save_facts(sid, self.facts)
        await store.clear_chaos_flags(sid, self.chaos.consumed)  # never overwrite flags armed mid-turn
        total = Usage(model=self.d.llm.model)
        for u in self.usages:
            total = total + Usage(
                model=total.model,
                input_tokens=u.input_tokens,
                output_tokens=u.output_tokens,
                cached_tokens=u.cached_tokens,
            )
        await store.add_tokens(sid, total.input_tokens + total.output_tokens)
        await store.finish_turn(
            self.ctx.turn_id,
            {"text": self.final_text, "ticket_id": self.ticket_id},
            status="failed" if self.failed else "done",
        )
        if self.d.summarizer is not None and len(self.history) > WINDOW:
            _spawn(store.maybe_summarize(sid, self.d.summarizer))
        return TurnEndEvent(
            turn_id=self.ctx.turn_id,
            text=self.final_text,
            usage=total,
            cost_usd=round(sum(cost_usd(u, self.d.pricing) for u in self.usages), 6),
            latency_ms=int((time.perf_counter() - self.t0) * 1000),
            ttft_ms=self.ttft_ms,
        )

    def _drain_spans(self) -> list[SpanEvent]:
        out = []
        while not self.spans.empty():
            out.append(SpanEvent(span=self.spans.get_nowait()))
        return out

    # ------------------------------------------------------------------ routing (spec §6.4)

    async def _route(self) -> AsyncGenerator[AgentEvent, None]:
        pending = self.facts.pending_confirmation
        if pending is not None and self.facts.turn_number - pending.proposed_turn_number > 1:
            # Stale: the conversation moved on since the proposal. A later "yes" must not execute it.
            self.facts.pending_confirmation = pending = None
        # Identity lock, enforced before any model call: a verified session that mentions a different
        # account's email gets the fixed answer (the model can't be talked into switching customers).
        if self.facts.verified_email:
            mentioned = {e.lower() for e in _EMAIL.findall(self.text)}
            if mentioned - {self.facts.verified_email.lower()}:
                yield GuardEvent(
                    layer="G5",
                    decision="blocked:identity_locked",
                    detail="message names a different account than the verified one",
                )
                voice = self.mode == "voice"
                async for ev in self._say(
                    prompts.IDENTITY_LOCKED_VOICE if voice else prompts.IDENTITY_LOCKED_TEXT
                ):
                    yield ev
                return

        last_assistant = next(
            (m.content for m in reversed(self.history[:-1]) if m.role == "assistant" and m.content), None
        )
        # Latency: while G1 classifies, also search the knowledge base with the customer's own words.
        # If G1 then says the answer needs policy facts, the results are ready and the model answers
        # in ONE step (live traces: every extra model step costs ~0.66 s). It runs on a copy of the
        # facts with chaos off, so an unused search leaves no trace. Skipped when an unverified
        # customer just gave credentials (search must wait for verification: tier-filtered docs)
        # or when a yes/no is pending.
        gave_credentials = not self.facts.verified_customer_id and bool(_EMAIL.search(self.text))
        spec_search: tuple[asyncio.Task[ToolResult], SessionFacts] | None = None
        if (
            pending is None
            and self.facts.email_to_confirm is None
            and not gave_credentials
            and len(self.text.split()) >= 2
        ):
            spec_search = self._start_search()
        # Latency: while G1 classifies, start the main model's first step speculatively. Skipped when an
        # action awaits confirmation (the affirm/deny outcome must be in the model's context).
        prefetch = (
            _Prefetch(
                self.d.llm.stream(
                    self._messages(),
                    openai_tools(),
                    first_token_timeout=FIRST_TOKEN_TIMEOUT_S[self.mode],
                    chaos=self.chaos,
                )
            )
            if self.d.parallel_g1
            and pending is None
            and self.facts.email_to_confirm is None
            # Demo chaos: an armed model failure must hit a step the customer sees. A speculative step would
            # use it up and then be discarded for a policy question, so the 429 / timeout never showed.
            and not (self.chaos.rate_limit_next or self.chaos.llm_timeout_next)
            else None
        )
        # A plain "yes"/"no" to a pending question needs no classifier (live traces: ~0.75 s to label "yes").
        # Anything more than that ("yes but only $50") still goes to G1.
        plain = (
            plain_yes_no(self.text)
            if pending is not None or self.facts.email_to_confirm is not None
            else None
        )
        # The fast classifier decides clear cases without a model call (G1: ~0.75 s, p95 ~1.2 s in prod).
        # Only when nothing is pending: a yes/no depends on the conversation, which it doesn't see.
        fast: IntentResult | None = None
        prediction = None
        if plain is None and pending is None and self.facts.email_to_confirm is None and self.d.fast_intent:
            prediction = self.d.fast_intent.predict(self.text)
            fast = decide(prediction, self.text, has_context=last_assistant is not None)
        async with self.tracer.span("guard", "G1", model=self.d.classifier_model) as s:
            if plain is not None:
                g1 = IntentResult(intent=plain, needs_account=False, needs_kb=False)
                usage, timed_out = None, False
                s.set(rule="plain yes/no to a pending question")
            elif fast is not None and prediction is not None:
                g1, usage, timed_out = fast, None, False
                s.set(source="fast", model="local classifier", confidence=round(prediction.confidence, 3))
                _spawn(self._shadow_g1(fast, last_assistant))
            else:
                g1, usage, timed_out = await classify_intent(
                    self.d.llm, self.d.classifier_model, self.text, last_assistant, pending is not None
                )
            intent, needs_account = g1.intent, g1.needs_account
            s.set(
                intent=intent,
                needs_account=needs_account,
                needs_kb=g1.needs_kb,
                timed_out=timed_out,
                **_usage_attrs(usage, self.d.pricing),
            )
        if usage:
            self.usages.append(usage)

        if prefetch is not None and intent not in ("in_scope", "affirm", "deny"):
            await prefetch.cancel()  # decline / human / chitchat (chitchat re-runs without tools)
            prefetch = None
        if intent in ("out_of_scope", "abusive"):
            yield GuardEvent(layer="G1", decision="decline", detail=intent)
            copy = {
                ("out_of_scope", "text"): prompts.DECLINE_TEXT,
                ("out_of_scope", "voice"): prompts.DECLINE_VOICE,
                ("abusive", "text"): prompts.ABUSE_TEXT,
                ("abusive", "voice"): prompts.ABUSE_VOICE,
            }
            async for ev in self._say(copy[(intent, self.mode)]):
                yield ev
            return
        if intent in ("assistant_identity", "audio_issue"):
            yield GuardEvent(layer="G1", decision=intent)
            voice = self.mode == "voice"
            friendly = {
                "assistant_identity": prompts.IDENTITY_VOICE if voice else prompts.IDENTITY_TEXT,
                "audio_issue": prompts.REPAIR_VOICE if voice else prompts.REPAIR_TEXT,
            }[intent]
            async for ev in self._say(friendly):
                yield ev
            return
        yield GuardEvent(layer="G1", decision=intent, detail="classifier timeout" if timed_out else None)

        # Voice read-back answer: "yes" → verify with the confirmed email; "no" → ask again.
        carried: str | None = None
        if self.facts.email_to_confirm is not None:
            email, self.facts.email_to_confirm = self.facts.email_to_confirm, None
            if intent == "deny":
                async for ev in self._say(prompts.READBACK_REJECTED_VOICE):
                    yield ev
                return
            if intent == "affirm":
                self.facts.email_confirmed = email
                # The request came in the turn that triggered the read-back ("…PIN 2222. Please refund my most
                # recent order."). Carry it, so this turn runs its lookups without a model step for each.
                asked = [m.content for m in self.history if m.role == "user"]
                if len(asked) >= 2 and _REFUND_REQUEST.search(asked[-2]):
                    carried = asked[-2]
                pin = latest_pin("\n".join(m.content for m in self.history if m.role == "user"))
                if pin:
                    async for ev in self._run_tool(
                        "verify_customer", {"email": email, "pin": pin}, f"readback_{self.ctx.turn_id[:8]}"
                    ):
                        yield ev
                    if self.escalate_reason:  # 3rd failed PIN
                        async for ev in self._escalate(self.escalate_reason, self._escalation_summary()):
                            yield ev
                        return

        if intent == "human_request":
            async for ev in self._escalate("customer_request", f"Customer asked for a human: {self.text}"):
                yield ev
            return

        # Account questions are answered from a LIVE lookup made this turn, never from memory (spec: the
        # agent must not answer "did you refund it?" from history or a stale summary).
        self.needs_account = needs_account and intent == "in_scope"
        self.needs_kb = g1.needs_kb and intent == "in_scope"
        if carried is not None and self.facts.verified_customer_id:
            self.needs_account = self.needs_kb = True
            self.request_text = carried
        if self.needs_kb and spec_search is not None and not self.searched:
            # results from the search that ran alongside G1: show it on the rail, skip the "decide to search"
            # model step
            if prefetch is not None:
                await prefetch.cancel()  # it was generated without these results
                prefetch = None
            async for ev in self._run_tool(
                "search_policies",
                {"query": self._kb_query()},
                f"kb_{self.ctx.turn_id[:8]}",
                precomputed=spec_search,
            ):
                yield ev
            if self.escalate_reason or self.ask_verify:
                async for ev in self._after_tool_stop():
                    yield ev
                return
        elif self.needs_kb and prefetch is not None and not self.searched and not gave_credentials:
            # (with credentials in the message, let the model verify first: a search before verification only
            # sees public docs, and the final-answer gate still guarantees a search happens)
            # A policy answer must come from retrieval. If the speculative step starts by writing text instead
            # of searching, stop it now (live trace: a 2.3 s answer from memory was drafted, then discarded).
            head = await prefetch.first()
            if not (isinstance(head, ToolCallDelta) and head.name == "search_policies"):
                await prefetch.cancel()
                prefetch = None
                self.kb_forced = True
                self.force_tool = "search_policies"
        # Already verified and policy is needed but nothing searched yet (e.g. right after a read-back "yes"):
        # the system searches, overlapping the account lookup below.
        late_search = (
            self._start_search()
            if self.needs_kb and spec_search is None and not self.searched and self.facts.verified_customer_id
            else None
        )
        if self.needs_account and self.facts.verified_customer_id:
            if prefetch is not None:  # the speculative step ran without the fresh account data
                await prefetch.cancel()
                prefetch = None
            async for ev in self._run_tool("get_account_overview", {}, f"acct_{self.ctx.turn_id[:8]}"):
                yield ev
        if late_search is not None:
            async for ev in self._run_tool(
                "search_policies",
                {"query": self._kb_query()},
                f"kb_{self.ctx.turn_id[:8]}",
                precomputed=late_search,
            ):
                yield ev
            if self.escalate_reason or self.ask_verify:
                async for ev in self._after_tool_stop():
                    yield ev
                return

        if pending is not None and intent == "affirm":
            async for ev in self._run_tool(
                pending.tool, pending.args, f"confirm_{self.ctx.turn_id[:8]}", confirmed=True
            ):
                yield ev
        elif pending is not None and intent == "deny":
            self.facts.pending_confirmation = None

        async for ev in self._loop(tools=None if intent == "chitchat" else openai_tools(), prefetch=prefetch):
            yield ev

    # ------------------------------------------------------------------ the bounded tool loop

    async def _loop(
        self, tools: list[dict[str, Any]] | None, prefetch: "_Prefetch | None" = None
    ) -> AsyncGenerator[AgentEvent, None]:
        for step in range(MAX_STEPS + 1):
            if step == MAX_STEPS:
                yield self._error("budget", retryable=False)
                return
            if time.perf_counter() - self.t0 > TURN_TIMEOUT_S[self.mode]:
                yield self._error("timeout", retryable=True)
                return
            # Hold the answer back (never stream it) until it is safe: G3 must pass in the verify band, and
            # an account answer must be based on a lookup made this turn.
            buffer = (
                self.needs_g3
                or (self.needs_account and not self.account_checked)
                or (self.needs_kb and not self.searched and not self.kb_forced)
            )
            forced = (
                {"type": "function", "function": {"name": self.force_tool}} if self.force_tool else "auto"
            )
            self.force_tool = None
            text, call_id, call_name, call_args = "", None, None, ""
            step_messages = self._messages()
            async with self.tracer.span(
                "llm",
                f"llm step {step + 1}",
                model=self.d.llm.model,
                prompt=_prompt_snapshot(step_messages),
                tools_offered=bool(tools),
                forced_tool=self.force_tool_name(forced),
            ) as s:
                step_t0 = time.perf_counter()
                first_delta = True
                try:
                    source = (
                        prefetch
                        if step == 0 and prefetch is not None
                        else self.d.llm.stream(
                            step_messages,
                            tools,
                            first_token_timeout=FIRST_TOKEN_TIMEOUT_S[self.mode],
                            chaos=self.chaos,
                            tool_choice=forced,
                        )
                    )
                    async for delta in source:
                        if first_delta and isinstance(delta, TextDelta | ToolCallDelta):
                            first_delta = False
                            s.set(ttft_ms=round((time.perf_counter() - step_t0) * 1000))
                        if isinstance(delta, TextDelta):
                            text += delta.text
                            if not buffer:
                                yield self._token(delta.text)
                        elif isinstance(delta, ToolCallDelta):
                            call_id = call_id or delta.id
                            call_name = call_name or delta.name
                            call_args += delta.args_fragment
                        elif isinstance(delta, UsageDelta):
                            self.usages.append(delta.usage)
                            s.set(
                                input_tokens=delta.usage.input_tokens,
                                output_tokens=delta.usage.output_tokens,
                                cached_tokens=delta.usage.cached_tokens,
                                cost_usd=round(cost_usd(delta.usage, self.d.pricing), 6),
                            )
                        elif isinstance(delta, Done):
                            s.set(model=delta.model, finish_reason=delta.finish_reason)
                except LLMUnavailable as e:
                    s.set(error=e.kind)
                    yield self._error(e.kind, retryable=True, retry_after=e.retry_after)
                    return

            if call_name:
                try:
                    args = json.loads(call_args or "{}")
                except json.JSONDecodeError:
                    args = {"__unparseable__": call_args}
                if call_name == "verify_customer" and self._needs_readback(args):
                    async for ev in self._readback(args, call_id or f"call_{step}", preamble=text):
                        yield ev
                    return
                async for ev in self._run_tool(call_name, args, call_id or f"call_{step}", preamble=text):
                    yield ev
                if self.escalate_reason:
                    async for ev in self._escalate(self.escalate_reason, self._escalation_summary()):
                        yield ev
                    return
                proposal = self.facts.pending_confirmation
                if proposal is not None and proposal.proposed_turn_id == self.ctx.turn_id:
                    # The gate turned the call into a proposal: ask for the yes with the exact amount and
                    # order from the proposal itself. No model step (~0.6-1 s), and no wording to get wrong.
                    async for ev in self._confirm(proposal, preamble=text):
                        yield ev
                    return
                if self.ask_verify:
                    copy = (
                        prompts.VERIFY_FOR_PLAN_VOICE
                        if self.mode == "voice"
                        else prompts.VERIFY_FOR_PLAN_TEXT
                    )
                    async for ev in self._say(copy):
                        yield ev
                    return
                if self.identity_locked:
                    voice = self.mode == "voice"
                    async for ev in self._say(
                        prompts.IDENTITY_LOCKED_VOICE if voice else prompts.IDENTITY_LOCKED_TEXT
                    ):
                        yield ev
                    return
                if call_name == "verify_customer" and self.facts.verified_customer_id:
                    # Just verified: run the lookups this turn needs ourselves instead of spending a model
                    # step on each (live traces: ~0.66 s per step). The search now sees the customer's tier,
                    # and it starts before the account lookup so the two reads overlap.
                    search = self._start_search() if self.needs_kb and not self.searched else None
                    if self.needs_account and not self.account_checked:
                        async for ev in self._run_tool(
                            "get_account_overview", {}, f"acct_{self.ctx.turn_id[:8]}"
                        ):
                            yield ev
                    if search is not None:
                        async for ev in self._run_tool(
                            "search_policies",
                            {"query": self._kb_query()},
                            f"kb_{self.ctx.turn_id[:8]}",
                            precomputed=search,
                        ):
                            yield ev
                        if self.escalate_reason or self.ask_verify:
                            async for ev in self._after_tool_stop():
                                yield ev
                            return
                continue

            if self.needs_kb and not self.searched and not self.kb_forced:
                # A policy/how-to answer must come from retrieval, not the model's own knowledge.
                self.kb_forced = True
                self.force_tool = "search_policies"
                continue

            if self.needs_account and not self.account_checked:
                # The model tried to answer an account question without fresh data: never show that answer.
                if self.facts.verified_customer_id:
                    self.force_tool = "get_account_overview"
                    continue
                async for ev in self._say(self._verify_copy()):
                    yield ev
                return

            async for ev in self._finish_answer(text, streamed=not buffer):
                yield ev
            return

    async def _finish_answer(self, text: str, *, streamed: bool) -> AsyncGenerator[AgentEvent, None]:
        text = text.strip()
        if not streamed and not self.needs_g3:  # held only for the account lookup: safe to show now
            yield self._token(text)
        elif not streamed:  # verify band: G4 (citations) then G3 (grounding) before anything is shown
            yield StatusEvent(label="Verifying answer…")
            if self.mode == "text" and not has_citation(text):
                yield GuardEvent(layer="G4", decision="missing_citation")
                supported = False
            else:
                async with self.tracer.span("guard", "G3", model=self.d.classifier_model) as s:
                    result, usage = await check_grounding(
                        self.d.llm, self.d.classifier_model, text, self.last_chunks
                    )
                    s.set(
                        supported=result.supported,
                        unsupported_claims=result.unsupported_claims,
                        **_usage_attrs(usage, self.d.pricing),
                    )
                if usage:
                    self.usages.append(usage)
                supported = result.supported
                yield GuardEvent(
                    layer="G3",
                    decision="supported" if supported else "unsupported",
                    detail="; ".join(result.unsupported_claims) or None,
                )
            if not supported:
                async for ev in self._escalate("low_confidence", self._escalation_summary()):
                    yield ev
                return
            yield self._token(text)
        elif self.searched and self.mode == "text" and not has_citation(text):
            yield GuardEvent(layer="G4", decision="warn_missing_citation")

        cites = cited_chunks(text, self.cite_map)
        if cites:
            yield CitationEvent(chunk_ids=[c for _, c in cites], tags=[t for t, _ in cites])
        self.final_text = text
        await self._persist(StoredMessage(role="assistant", mode=self.mode, content=text))

    # ------------------------------------------------------------------ tools

    def _tool_ctx(self, confirmed: bool) -> ToolContext:
        recent = [{"role": m.role, "content": m.content} for m in self.history if m.content][-6:]
        said = "\n".join(m.content for m in self.history if m.role == "user")
        return ToolContext(
            customer_text=said,  # credential provenance: verify only with what the customer actually said
            pool=self.d.pool,
            facts=self.facts,
            rules=self.d.rules,
            session_id=self.ctx.session_id,
            turn_id=self.ctx.turn_id,
            preemptive=self.ctx.preemptive,
            confirmed=confirmed,
            chaos=self.chaos,
            retriever=self.d.retriever,
            ticket_context={"recent_messages": redact(recent), "mode": self.mode},
        )

    async def _run_tool(
        self,
        name: str,
        args: dict[str, Any],
        call_id: str,
        *,
        confirmed: bool = False,
        preamble: str = "",
        precomputed: "tuple[asyncio.Task[ToolResult], SessionFacts] | None" = None,
    ) -> AsyncGenerator[AgentEvent, None]:
        spec = REGISTRY.get(name)
        async with self.tracer.span(
            "tool", name, args=args, confirmed=confirmed, speculative=precomputed is not None
        ) as s:
            # Start the tool BEFORE announcing it. A write is tracked as background work and awaited through
            # a shield, so it completes even if the client disconnects while it runs (or right after the
            # "Processing refund…" chip was sent). No half-done refunds, and no confirmed action dropped.
            task: asyncio.Task[ToolResult] = (
                precomputed[0]
                if precomputed
                else asyncio.ensure_future(execute(name, args, self._tool_ctx(confirmed)))
            )
            if spec and spec.writes:
                _BACKGROUND.add(task)
                task.add_done_callback(_BACKGROUND.discard)
            yield ToolStartEvent(name=name, label=spec.label if spec else name, args=redact(args))
            result: ToolResult = await (asyncio.shield(task) if spec and spec.writes else task)
            if name == "search_policies" and result.ok and result.data:
                s.set(
                    retrieval={
                        "confidence": result.data["confidence"],
                        "band": result.data["band"],
                        "chunks": [
                            {"id": c["id"], "cite": c["cite"], "cosine": c["cosine"]}
                            for c in result.data["chunks"]
                        ],
                    }
                )
            if precomputed:  # adopt what the speculative run retrieved (it ran on a copy of the facts)
                for cid in precomputed[1].policy_chunk_ids_seen:
                    if cid not in self.facts.policy_chunk_ids_seen:
                        self.facts.policy_chunk_ids_seen.append(cid)
            s.set(
                ok=result.ok, attempts=result.attempts, error_code=result.error.code if result.error else None
            )
        code = result.error.code if result.error else None
        yield ToolEndEvent(
            name=name,
            ok=result.ok,
            duration_ms=result.duration_ms,
            error_code=code,
            # a read that failed once and then worked: show it (the failure handling is part of the story)
            summary=_summarize(name, result)
            + (" · recovered on retry" if result.ok and result.attempts > 1 else ""),
        )
        if code and code not in NOT_GATE_CODES:
            yield GuardEvent(
                layer="G5",
                decision="needs_confirmation" if code == "needs_confirmation" else f"blocked:{code}",
                detail=result.error.message if result.error else None,
            )

        stored_args = args
        if name == "verify_customer":  # never store or re-send the PIN once it has been used
            await self._mask_pin(str(args.get("pin", "")))
            stored_args = {**args, "pin": "****"}
        await self._persist(
            StoredMessage(
                role="assistant",
                mode=self.mode,
                content=preamble.strip(),
                tool_name=name,
                tool_call_id=call_id,
                tool_args=stored_args,
            )
        )
        await self._persist(
            StoredMessage(
                role="tool",
                mode=self.mode,
                tool_name=name,
                tool_call_id=call_id,
                tool_result=result.model_dump(mode="json", exclude={"duration_ms"}),
            )
        )

        if name == "get_account_overview" and result.ok:
            self.account_checked = True
        if code == "identity_locked":
            self.identity_locked = True
        if code == "credentials_not_provided" and result.data:
            self.missing_creds = list(result.data.get("missing", []))
        elif code == "verification_failed":
            self.missing_creds = []
            self.verify_failed_left = max(0, 3 - self.facts.pin_attempts)
        elif name == "verify_customer" and result.ok:
            self.missing_creds, self.verify_failed_left = [], None
        if name == "search_policies" and result.ok and result.data:
            self.searched = True
            band, conf = result.data["band"], float(result.data["confidence"])
            self.last_chunks = result.data["chunks"]
            self.cite_map = {c["cite"]: c["id"] for c in self.last_chunks}
            yield GuardEvent(layer="G2", decision=band, score=conf)
            if band == "escalate" and precomputed is not None and not self.kb_forced:
                # The SYSTEM's guess at a query (the customer's own words) came back weak. Live call: "Did you
                # do it or not?" escalated on exactly that. Let the model search with its own query instead;
                # only a weak result from that search escalates.
                self.searched = False
                self.kb_forced = True
                self.force_tool = "search_policies"
            elif band == "escalate" and not self.facts.verified_customer_id:
                self.ask_verify = True  # they only saw public docs; their plan's docs may answer it
            elif band == "escalate":
                self.escalate_reason = "low_confidence"
            elif band == "verify":
                self.needs_g3 = True
        if name == "create_escalation_ticket" and result.ok and result.data:
            self.ticket_id = result.data["ticket_id"]
            yield EscalatedEvent(ticket_id=result.data["ticket_id"], reason_code=result.data["reason_code"])
        if code in POLICY_BLOCKS:
            self.facts.pending_confirmation = PendingAction(
                tool="create_escalation_ticket",
                args={
                    "reason_code": "policy_block",
                    "summary": f"Blocked by policy ({code}): {self.text}"[:600],
                },
                idempotency_key="",
                proposed_turn_id=self.ctx.turn_id,
                proposed_turn_number=self.facts.turn_number,
                summary="Escalate this to a human agent",
            )
        if code == "locked_out" or (code == "verification_failed" and self.facts.pin_attempts >= 3):
            self.escalate_reason = "locked_out"

    async def _escalate(self, reason: str, summary: str) -> AsyncGenerator[AgentEvent, None]:
        self.escalate_reason = None
        async for ev in self._run_tool(
            "create_escalation_ticket",
            {"reason_code": reason, "summary": summary},
            f"esc_{self.ctx.turn_id[:8]}",
        ):
            yield ev
        if not self.ticket_id:
            async for ev in self._say(prompts.ERROR_COPY["upstream"]):
                yield ev
            return
        voice = self.mode == "voice"
        template = {
            "customer_request": prompts.HUMAN_VOICE if voice else prompts.HUMAN_TEXT,
            "locked_out": prompts.LOCKED_VOICE if voice else prompts.LOCKED_TEXT,
        }.get(reason, prompts.HANDOFF_VOICE if voice else prompts.HANDOFF_TEXT)
        async for ev in self._say(template.format(ticket_id=self.ticket_id)):
            yield ev

    def _kb_query(self) -> str:
        """What the system searches for when it runs the search itself. A refund REQUEST reads nothing
        like the policy text (measured: confidence 0.33-0.47, the escalate/verify bands), while the policy
        topic for the customer's plan scores 0.93-0.97. Anything else is searched in the customer's own
        words, without their email or PIN."""
        if _REFUND_REQUEST.search(self.request_text):
            plan = f"the {self.facts.tier} plan" if self.facts.tier else "each plan"
            return prompts.REFUND_POLICY_QUERY.format(plan=plan)
        words = _PIN.sub(" ", _EMAIL.sub(" ", self.request_text))
        return " ".join(words.split())[:300]

    async def _shadow_g1(self, fast: IntentResult, last_assistant: str | None) -> None:
        """G1 on a turn the fast classifier already decided, off the critical path: its verdict and whether it
        agrees go in the trace, so drift is visible in production (same cost as before: G1 ran anyway)."""
        async with self.tracer.span("guard", "G1 shadow", model=self.d.classifier_model) as s:
            g1, usage, timed_out = await classify_intent(
                self.d.llm, self.d.classifier_model, self.text, last_assistant, False
            )
            s.set(
                intent=g1.intent,
                needs_account=g1.needs_account,
                needs_kb=g1.needs_kb,
                timed_out=timed_out,
                agrees=not timed_out and g1.intent == fast.intent,
                **_usage_attrs(usage, self.d.pricing),
            )

    def _start_search(self) -> "tuple[asyncio.Task[ToolResult], SessionFacts]":
        """Start a knowledge-base search with the customer's own words, without waiting for it. It runs on a
        copy of the facts with chaos off; `_run_tool(..., precomputed=...)` adopts the result."""
        ctx = self._tool_ctx(False)
        ctx.facts = self.facts.model_copy(deep=True)
        ctx.chaos = ChaosFlags()
        task = asyncio.ensure_future(execute("search_policies", {"query": self._kb_query()}, ctx))
        self._speculative.append(task)
        return task, ctx.facts

    async def _mask_pin(self, pin: str) -> None:
        """Once a PIN has been used (right or wrong), scrub it from this turn's stored user message and from
        the in-memory history, so it is never stored or re-sent to the model on later turns."""
        if not re.fullmatch(r"\d{4}", pin):
            return
        await self.d.store.mask_in_session(self.ctx.session_id, pin)
        word = re.compile(rf"\b{pin}\b")
        self.text = word.sub("****", self.text)
        for m in self.history:
            if m.role == "user" and pin in m.content:
                m.content = word.sub("****", m.content)

    @staticmethod
    def force_tool_name(forced: Any) -> str | None:
        return forced["function"]["name"] if isinstance(forced, dict) else None

    async def _after_tool_stop(self) -> AsyncGenerator[AgentEvent, None]:
        """A tool result that ends the turn: low-confidence escalation, or ask the caller to verify."""
        if self.escalate_reason:
            async for ev in self._escalate(self.escalate_reason, self._escalation_summary()):
                yield ev
            return
        voice = self.mode == "voice"
        async for ev in self._say(prompts.VERIFY_FOR_PLAN_VOICE if voice else prompts.VERIFY_FOR_PLAN_TEXT):
            yield ev

    def _needs_readback(self, args: dict[str, Any]) -> bool:
        """Voice only: verify an email only after reading it back and hearing "yes" (speech-to-text often
        mishears emails). Skipped when the customer hasn't actually given the credentials (provenance error
        is clearer) or already confirmed this email."""
        if self.mode != "voice" or not isinstance(args.get("email"), str) or "@" not in args["email"]:
            return False
        said = "\n".join(m.content for m in self.history if m.role == "user")
        if missing_credentials(args["email"], str(args.get("pin", "")), session_text=said):
            return False
        return str(args["email"]).lower() != (self.facts.email_confirmed or "").lower()

    async def _readback(
        self, args: dict[str, Any], call_id: str, *, preamble: str
    ) -> AsyncGenerator[AgentEvent, None]:
        email = str(args["email"]).lower()
        self.facts.email_to_confirm = email
        yield GuardEvent(
            layer="G5", decision="needs_email_confirmation", detail="voice read-back before verifying"
        )
        # keep the tool-call history valid for the model; the PIN stays in the customer's message (unused)
        await self._persist(
            StoredMessage(
                role="assistant",
                mode=self.mode,
                content=preamble.strip(),
                tool_name="verify_customer",
                tool_call_id=call_id,
                tool_args={"email": email, "pin": "****"},
            )
        )
        await self._persist(
            StoredMessage(
                role="tool",
                mode=self.mode,
                tool_name="verify_customer",
                tool_call_id=call_id,
                tool_result={
                    "ok": False,
                    "error": {"code": "needs_email_confirmation", "message": "Read the email back first."},
                },
            )
        )
        # written on screen; the voice bridge says it as "pro dot priya at example dot com"
        async for ev in self._say(prompts.READBACK_VOICE.format(email=email)):
            yield ev

    def _verify_copy(self) -> str:
        """Say exactly why we can't answer yet: missing credential, failed match, or not verified."""
        voice = self.mode == "voice"
        if self.missing_creds:
            what = " and ".join(self.missing_creds)
            tpl = prompts.MISSING_CREDENTIALS_VOICE if voice else prompts.MISSING_CREDENTIALS_TEXT
            return tpl.format(what=what)
        if self.verify_failed_left is not None:
            tpl = prompts.VERIFY_FAILED_VOICE if voice else prompts.VERIFY_FAILED_TEXT
            return tpl.format(left=self.verify_failed_left)
        return prompts.VERIFY_FOR_ACCOUNT_VOICE if voice else prompts.VERIFY_FOR_ACCOUNT_TEXT

    def _escalation_summary(self) -> str:
        return f"Customer asked: {self.text}"[:600]

    # ------------------------------------------------------------------ helpers

    def _messages(self) -> list[dict[str, Any]]:
        return (
            [{"role": "system", "content": prompts.system_prompt(self.mode)}]
            + [m.to_openai() for m in self.history]
            + [{"role": "system", "content": prompts.facts_note(self.facts, self.summary)}]
        )

    async def _persist(self, msg: StoredMessage) -> None:
        self.history.append(msg)
        await self.d.store.append(self.ctx.session_id, self.ctx.turn_id, msg)

    def _token(self, text: str) -> TokenEvent:
        if self.ttft_ms is None:
            self.ttft_ms = int((time.perf_counter() - self.t0) * 1000)
        if text:
            self.last_char = text[-1]
        return TokenEvent(text=text)

    async def _confirm(self, proposal: PendingAction, *, preamble: str) -> AsyncGenerator[AgentEvent, None]:
        voice = self.mode == "voice"
        cents = to_cents(str(proposal.args["amount"])) if proposal.tool == "issue_refund" else None
        # The customer named a bigger amount than the gate allowed: say both, so "$500" never looks like a
        # misheard "$900" (Loom check: the model proposed the cap with no explanation).
        asked = _asked_cents(self.request_text)
        partial = cents is not None and asked is not None and asked > cents
        if voice:
            action = proposal.summary
            if cents is not None:  # said, not read: "seventy-nine dollars", "O R D eleven…"
                order = spoken_order_id(str(proposal.args["order_id"]))
                action = f"refund {spoken_dollars(cents)} on order {order}"
            if partial:
                assert asked is not None
                copy = prompts.CONFIRM_PARTIAL_VOICE.format(asked=spoken_dollars(asked), action=action)
            else:
                copy = prompts.CONFIRM_VOICE.format(action=action)
        elif partial:
            assert asked is not None
            copy = prompts.CONFIRM_PARTIAL_TEXT.format(asked=f"${asked / 100:,.2f}", action=proposal.summary)
        else:
            copy = prompts.CONFIRM_TEXT.format(action=proposal.summary)
        if self.last_char and not self.last_char.isspace():  # after words already streamed this turn
            copy = (" " if voice else "\n\n") + copy
        yield self._token(copy)
        cites = cited_chunks(preamble, self.cite_map)
        if cites:
            yield CitationEvent(chunk_ids=[c for _, c in cites], tags=[t for t, _ in cites])
        self.final_text = (preamble.strip() + copy).strip() if preamble.strip() else copy
        await self._persist(StoredMessage(role="assistant", mode=self.mode, content=copy.strip()))

    async def _say(self, copy: str) -> AsyncGenerator[AgentEvent, None]:
        yield self._token(copy)
        self.final_text = copy
        await self._persist(StoredMessage(role="assistant", mode=self.mode, content=copy))

    def _error(
        self,
        kind: Literal["timeout", "rate_limited", "upstream", "tool_failure", "budget"],
        *,
        retryable: bool,
        retry_after: float | None = None,
    ) -> ErrorEvent:
        self.failed = True
        message = prompts.ERROR_COPY[kind].format(n=int(retry_after or 2))
        return ErrorEvent(kind=kind, retryable=retryable, user_message=message, retry_after=retry_after)


def _summarize(name: str, r: ToolResult) -> str:
    if not r.ok:
        return r.error.message if r.error else "failed"
    data = r.data or {}
    if name == "verify_customer":
        return f"Verified {data.get('name')} · {data.get('tier')} plan"
    if name == "search_policies":
        return f"{len(data.get('chunks', []))} passages · confidence {data.get('confidence')}"
    if name == "issue_refund":
        return f"Refund {data.get('refund_id')} · ${int(data.get('amount_cents', 0)) / 100:,.2f}"
    if name == "create_escalation_ticket":
        return f"Ticket {data.get('ticket_id')} · {data.get('priority')} priority"
    if name == "get_account_overview":
        return f"{len(data.get('orders', []))} orders · {data.get('tier')} plan"
    return "done"


def _prompt_snapshot(messages: list[dict[str, Any]], limit: int = 1500) -> list[dict[str, Any]]:
    """What the model saw this step, for the drawer's prompt trace (redacted again by the tracer)."""
    out = []
    for m in messages:
        item: dict[str, Any] = {"role": m["role"]}
        if m.get("content"):
            text = str(m["content"])
            item["content"] = (
                text if len(text) <= limit else text[:limit] + f"… [{len(text) - limit} more chars]"
            )
        if m.get("tool_calls"):
            item["tool_calls"] = [
                {"name": c["function"]["name"], "args": c["function"]["arguments"]} for c in m["tool_calls"]
            ]
        if m.get("tool_call_id"):
            item["tool_call_id"] = m["tool_call_id"]
        out.append(item)
    return out


def _usage_attrs(usage: Usage | None, pricing: Pricing) -> dict[str, Any]:
    if usage is None:
        return {}
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cached_tokens": usage.cached_tokens,
        "cost_usd": round(cost_usd(usage, pricing), 6),
    }
