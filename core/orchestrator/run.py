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
import logging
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
from core.orchestrator import prompts, replies, rules
from core.orchestrator.background import spawn, track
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
)
from core.orchestrator.speculation import Prefetch
from core.orchestrator.trace_attrs import prompt_snapshot, summarize_tool, usage_attrs
from core.pricing import Pricing, Usage, cost_usd
from core.rag.retriever import Retriever
from core.tools.gate import latest_pin
from core.tools.registry import REGISTRY, ToolContext, execute, openai_tools
from core.tools.schemas import PendingAction, SessionFacts, ToolResult
from core.tracing.redact import redact
from core.tracing.tracer import Span, SpanSink, Tracer, queue_sink

Mode = Literal["text", "voice"]
log = logging.getLogger("orchestrator")
MAX_STEPS = 6
FIRST_TOKEN_TIMEOUT_S = {"text": 8.0, "voice": 4.0}
TURN_TIMEOUT_S = {"text": 20.0, "voice": 12.0}
# Per-session cost guard. 60k cut off a thorough tester after 24 turns; 200k is ~80 turns, ~$0.05 at most.
TOKEN_BUDGET = 200_000
POLICY_BLOCKS = frozenset(
    {"over_cap", "outside_window", "refund_frequency", "contract_inactive", "order_not_owned"}
)
NOT_GATE_CODES = frozenset({"verification_failed", "tool_failure", "invalid_args", "unknown_tool"})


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
        self.middle_band = False  # the search landed between the thresholds (G3 territory)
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
        self.failed_email: str | None = None  # the email that didn't match (said back in voice)
        self.ticket_id: str | None = None
        self.request_text = user_text  # what a system search is about
        self.last_char = ""  # last character streamed to the customer this turn
        self.prefetch: Prefetch | None = None  # the speculative first step, while it may still be used
        self.halted = False  # a system lookup ended the turn (escalation, verify first)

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
            spawn(store.maybe_summarize(sid, self.d.summarizer))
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
        """One turn, in order: answers that need no model, the scope check (with the first model step and a
        knowledge search already running beside it), fixed replies, the lookups the system runs itself, a
        pending action's yes/no, then the bounded tool loop."""
        pending = self.facts.pending_confirmation
        if pending is not None and self.facts.turn_number - pending.proposed_turn_number > 1:
            # Stale: the conversation moved on since the proposal. A later "yes" must not execute it.
            self.facts.pending_confirmation = pending = None

        instant = self._instant_answer(pending)
        if instant is not None:
            guard, copy = instant
            yield guard
            async for ev in self._say(copy):
                yield ev
            return

        last_assistant = next(
            (m.content for m in reversed(self.history[:-1]) if m.role == "assistant" and m.content), None
        )
        gave_credentials = not self.facts.verified_customer_id and bool(rules.EMAIL.search(self.text))
        # Started now, used only if the scope check says the turn needs them. The search runs on a copy of
        # the facts with chaos off, so an unused one leaves no trace. It waits when an unverified customer
        # just gave credentials: their plan's docs are only searchable after verification.
        spec_search = (
            self._start_search()
            if pending is None and not gave_credentials and len(self.text.split()) >= 2
            else None
        )
        self.prefetch = self._start_prefetch(pending)

        plain = rules.plain_yes_no(self.text) if pending is not None else None
        prediction = (
            self.d.fast_intent.predict(self.text)
            if plain is None and pending is None and self.d.fast_intent
            else None
        )
        fast = decide(prediction, self.text, has_context=last_assistant is not None) if prediction else None
        if plain is None and fast is None:
            # the scope check is a model call this turn (~0.6-1.5 s): voice may cover it with a filler
            yield StatusEvent(label="Checking your request…")
        g1, timed_out = await self._scope_check(plain, fast, prediction, pending, last_assistant)
        intent = g1.intent

        if self.prefetch is not None and intent not in ("in_scope", "affirm", "deny"):
            await self._drop_prefetch()  # decline, handoff, chitchat (chitchat re-runs without tools)
        fixed = replies.for_intent(intent, self.mode == "voice")
        if fixed is not None:  # off topic, abusive, "who are you", call trouble: no tools, no model
            declined = intent in ("out_of_scope", "abusive")
            decision, detail = ("decline", intent) if declined else (intent, None)
            yield GuardEvent(layer="G1", decision=decision, detail=detail)
            async for ev in self._say(fixed):
                yield ev
            return
        yield GuardEvent(layer="G1", decision=intent, detail="classifier timeout" if timed_out else None)
        if intent == "human_request":
            async for ev in self._escalate("customer_request", f"Customer asked for a human: {self.text}"):
                yield ev
            return

        # Account questions are answered from a live lookup made this turn, never from memory.
        self.needs_account = g1.needs_account and intent == "in_scope"
        self.needs_kb = g1.needs_kb and intent == "in_scope" and not rules.status_question(self.text)
        async for ev in self._system_lookups(spec_search, gave_credentials):
            yield ev
        if self.halted:
            return

        if pending is not None and intent == "affirm":
            async for ev in self._run_tool(
                pending.tool, pending.args, f"confirm_{self.ctx.turn_id[:8]}", confirmed=True
            ):
                yield ev
        elif pending is not None and intent == "deny":
            self.facts.pending_confirmation = None

        async for ev in self._loop(
            tools=None if intent == "chitchat" else openai_tools(), prefetch=self.prefetch
        ):
            yield ev

    def _instant_answer(self, pending: PendingAction | None) -> tuple[GuardEvent, str] | None:
        """Turns answered before any model call: a verified session naming a different account (the model
        can't be talked into switching customers), and plain greetings, thanks and goodbyes. Not while a
        yes/no is pending ("ok thanks" might be the yes)."""
        voice = self.mode == "voice"
        if self.facts.verified_email:
            mentioned = {e.lower() for e in rules.EMAIL.findall(self.text)}
            if mentioned - {self.facts.verified_email.lower()}:
                guard = GuardEvent(
                    layer="G5",
                    decision="blocked:identity_locked",
                    detail="message names a different account than the verified one",
                )
                return guard, prompts.IDENTITY_LOCKED_VOICE if voice else prompts.IDENTITY_LOCKED_TEXT
        talk = rules.small_talk(self.text) if pending is None else None
        if talk is not None:
            return GuardEvent(layer="G1", decision="closing"), replies.small_talk(talk, voice)
        return None

    def _start_prefetch(self, pending: PendingAction | None) -> Prefetch | None:
        """The main model's first step, started alongside the scope check. Not when a yes/no is pending (its
        outcome must be in the model's context), and not when a demo model failure is armed (the speculative
        step would use it up and be discarded, so the 429 or timeout would never show)."""
        if (
            not self.d.parallel_g1
            or pending is not None
            or self.chaos.rate_limit_next
            or self.chaos.llm_timeout_next
        ):
            return None
        stream = self.d.llm.stream(
            self._messages(),
            openai_tools(),
            first_token_timeout=FIRST_TOKEN_TIMEOUT_S[self.mode],
            chaos=self.chaos,
        )
        return Prefetch(stream)

    async def _drop_prefetch(self) -> None:
        if self.prefetch is not None:
            await self.prefetch.cancel()
            self.prefetch = None

    async def _scope_check(
        self,
        plain: str | None,
        fast: IntentResult | None,
        prediction: Any,
        pending: PendingAction | None,
        last_assistant: str | None,
    ) -> tuple[IntentResult, bool]:
        """G1. A plain yes/no to a pending question is decided by rule; a clear turn by the local classifier
        (~1 ms, with G1 re-checking it in the background); anything else by the G1 model call."""
        async with self.tracer.span("guard", "G1", model=self.d.classifier_model) as s:
            usage = None
            timed_out = False
            if plain is not None:
                g1 = IntentResult(intent=plain, needs_account=False, needs_kb=False)
                s.set(rule="plain yes/no to a pending question")
            elif fast is not None:
                g1 = fast
                s.set(source="fast", model="local classifier", confidence=round(prediction.confidence, 3))
                spawn(self._shadow_g1(fast, last_assistant))
            else:
                g1, usage, timed_out = await classify_intent(
                    self.d.llm, self.d.classifier_model, self.text, last_assistant, pending is not None
                )
            s.set(
                intent=g1.intent,
                needs_account=g1.needs_account,
                needs_kb=g1.needs_kb,
                timed_out=timed_out,
                **usage_attrs(usage, self.d.pricing),
            )
        if usage:
            self.usages.append(usage)
        return g1, timed_out

    async def _system_lookups(
        self, spec_search: "tuple[asyncio.Task[ToolResult], SessionFacts] | None", gave_credentials: bool
    ) -> AsyncGenerator[AgentEvent, None]:
        """The lookups this turn needs, run by the system instead of costing a model step each: the policy
        search (adopting the one that ran beside the scope check, or starting one) and the live account
        overview, overlapped. Sets self.halted if a search result ends the turn (escalation, verify first)."""
        if self.needs_kb and spec_search is not None and not self.searched:
            await self._drop_prefetch()  # it was generated without these results
            async for ev in self._adopt_search(spec_search):
                yield ev
            if self.halted:
                return
        elif self.needs_kb and self.prefetch is not None and not self.searched and not gave_credentials:
            # A policy answer must come from retrieval. If the speculative step starts writing text instead of
            # searching, stop it and force a search (a 2.3 s answer from memory was once drafted, then thrown
            # away). With credentials in the message the model verifies first: before that, only public docs.
            head = await self.prefetch.first()
            if not (isinstance(head, ToolCallDelta) and head.name == "search_policies"):
                await self._drop_prefetch()
                self.kb_forced = True
                self.force_tool = "search_policies"
        late_search = (
            self._start_search()
            if self.needs_kb and spec_search is None and not self.searched and self.facts.verified_customer_id
            else None
        )
        if self.needs_account and self.facts.verified_customer_id:
            await self._drop_prefetch()  # it ran without the fresh account data
            async for ev in self._run_tool("get_account_overview", {}, f"acct_{self.ctx.turn_id[:8]}"):
                yield ev
        if late_search is not None:
            async for ev in self._adopt_search(late_search):
                yield ev

    async def _adopt_search(
        self, search: "tuple[asyncio.Task[ToolResult], SessionFacts]"
    ) -> AsyncGenerator[AgentEvent, None]:
        async for ev in self._run_tool(
            "search_policies",
            {"query": rules.search_query(self.request_text, self.facts.tier)},
            f"kb_{self.ctx.turn_id[:8]}",
            precomputed=search,
        ):
            yield ev
        if self.escalate_reason or self.ask_verify:
            self.halted = True
            async for ev in self._after_tool_stop():
                yield ev

    # ------------------------------------------------------------------ the bounded tool loop

    async def _loop(
        self, tools: list[dict[str, Any]] | None, prefetch: "Prefetch | None" = None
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
                prompt=prompt_snapshot(step_messages),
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
                failed = call_name == "verify_customer" and self.verify_failed_left is not None
                if failed and self.mode == "voice":
                    # no read-back before verifying: a mismatch says which email it heard, so it can be fixed
                    async for ev in self._say(self._verify_copy()):
                        yield ev
                    return
                if call_name == "verify_customer" and self.facts.verified_customer_id:
                    # Just verified: run the lookups this turn needs ourselves instead of spending a model
                    # step on each (~0.66 s per step). The search now sees the customer's tier,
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
                            {"query": rules.search_query(self.request_text, self.facts.tier)},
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
                        **usage_attrs(usage, self.d.pricing),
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
        if self.mode == "voice" and self.middle_band and text:
            spawn(self._grounding_after_speaking(text))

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
                track(task)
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
            summary=summarize_tool(name, result)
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
            self.failed_email = str(args.get("email", "")).lower()
        elif name == "verify_customer" and result.ok:
            self.missing_creds, self.verify_failed_left = [], None
        if name == "search_policies" and result.ok and result.data:
            self.searched = True
            band, conf = result.data["band"], float(result.data["confidence"])
            self.last_chunks = result.data["chunks"]
            self.cite_map = {c["cite"]: c["id"] for c in self.last_chunks}
            yield GuardEvent(layer="G2", decision=band, score=conf)
            if band == "escalate" and precomputed is not None and not self.kb_forced:
                # The system's own guess at a query (the customer's words, e.g. "did you do it or not?")
                # came back weak. That says little about the question, so the model searches with its own
                # query; only a weak result from that search escalates.
                self.searched = False
                self.kb_forced = True
                self.force_tool = "search_policies"
            elif band == "escalate" and not self.facts.verified_customer_id:
                self.ask_verify = True  # they only saw public docs; their plan's docs may answer it
            elif band == "escalate":
                self.escalate_reason = "low_confidence"
            elif band == "verify":
                # The grounding check holds the whole answer until it passes (3.6-4.5 s of silence in voice
                # calls). Chat keeps it; voice relies on the similarity threshold, which the brief allows
                # ("an explicit similarity threshold and/or a secondary verification check").
                self.needs_g3 = self.mode == "text"
                self.middle_band = True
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

    async def _grounding_after_speaking(self, text: str) -> None:
        """Voice doesn't hold a middle-band answer for G3 (that cost 3.6-4.5 s of silence), so the answer is
        checked after it is spoken, off the critical path. The verdict and any unsupported claims go to the
        trace, where the drawer shows them."""
        async with self.tracer.span("guard", "G3 after speaking", model=self.d.classifier_model) as s:
            result, usage = await check_grounding(self.d.llm, self.d.classifier_model, text, self.last_chunks)
            s.set(
                supported=result.supported,
                unsupported_claims=result.unsupported_claims,
                **usage_attrs(usage, self.d.pricing),
            )
        if not result.supported:
            log.warning("voice answer not supported by the retrieved policy: %s", result.unsupported_claims)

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
                **usage_attrs(usage, self.d.pricing),
            )

    def _start_search(self) -> "tuple[asyncio.Task[ToolResult], SessionFacts]":
        """Start a knowledge-base search with the customer's own words, without waiting for it. It runs on a
        copy of the facts with chaos off; `_run_tool(..., precomputed=...)` adopts the result."""
        ctx = self._tool_ctx(False)
        ctx.facts = self.facts.model_copy(deep=True)
        ctx.chaos = ChaosFlags()
        query = rules.search_query(self.request_text, self.facts.tier)
        task = asyncio.ensure_future(execute("search_policies", {"query": query}, ctx))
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

    def _verify_copy(self) -> str:
        said = "\n".join(m.content for m in self.history if m.role == "user")
        given = frozenset(
            name
            for name, present in (("email", rules.EMAIL.search(said)), ("PIN", latest_pin(said)))
            if present
        )
        return replies.cannot_answer_yet(
            voice=self.mode == "voice",
            missing=self.missing_creds,
            attempts_left=self.verify_failed_left,
            failed_email=self.failed_email,
            given=given,
        )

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
        copy = replies.confirmation(proposal, voice=voice, asked_cents=rules.asked_cents(self.request_text))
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
