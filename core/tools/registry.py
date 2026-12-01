"""Tool registry and the single execution path every tool call goes through:

validate args → idempotency lookup → load account → gate → chaos → run (3 s timeout) → retry (reads only)
"""

import asyncio
import hashlib
import json
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import asyncpg
from pydantic import BaseModel, ValidationError

from core.chaos import ChaosFlags
from core.config.rules import PolicyRules
from core.rag.retriever import Retriever
from core.tools import impl
from core.tools.gate import WRITE_TOOLS, check, missing_credentials, to_cents
from core.tools.schemas import (
    CreateEscalationTicketArgs,
    GetAccountOverviewArgs,
    IssueRefundArgs,
    PendingAction,
    SearchPoliciesArgs,
    SessionFacts,
    ToolError,
    ToolResult,
    UpdateAccountFieldArgs,
    VerifyCustomerArgs,
)

TOOL_TIMEOUT_S = 3.0


class TransientToolError(Exception):
    """Upstream hiccup (timeout, 5xx, injected chaos). Read tools retry once."""


@dataclass
class ToolContext:
    pool: asyncpg.Pool
    facts: SessionFacts
    rules: PolicyRules
    session_id: str
    turn_id: str
    preemptive: bool
    confirmed: bool
    chaos: ChaosFlags
    retriever: Retriever
    timeout_s: float = TOOL_TIMEOUT_S
    ticket_context: dict[str, Any] = field(default_factory=dict)  # e.g. recent messages, guard scores
    # What the customer actually said (all user messages / this turn). None = provenance not checked
    # (direct tool tests); the orchestrator always fills them.
    customer_text: str | None = None


Fn = Callable[..., Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    label: str  # status copy shown in the UI (Global Constraints)
    args_model: type[BaseModel]
    writes: bool
    fn: Fn


REGISTRY: dict[str, ToolSpec] = {
    s.name: s
    for s in [
        ToolSpec(
            "verify_customer", "Verifying account tier…", VerifyCustomerArgs, False, impl.verify_customer
        ),
        ToolSpec(
            "get_account_overview",
            "Loading account…",
            GetAccountOverviewArgs,
            False,
            impl.get_account_overview,
        ),
        ToolSpec(
            "search_policies", "Searching knowledge base…", SearchPoliciesArgs, False, impl.search_policies
        ),
        ToolSpec("issue_refund", "Processing refund…", IssueRefundArgs, True, impl.issue_refund),
        ToolSpec(
            "update_account_field",
            "Updating account…",
            UpdateAccountFieldArgs,
            True,
            impl.update_account_field,
        ),
        ToolSpec(
            "create_escalation_ticket",
            "Creating escalation ticket…",
            CreateEscalationTicketArgs,
            True,
            impl.create_escalation_ticket,
        ),
    ]
}
assert {n for n, s in REGISTRY.items() if s.writes} == WRITE_TOOLS


def openai_tools(names: set[str] | None = None) -> list[dict[str, Any]]:
    out = []
    for spec in REGISTRY.values():
        if names is not None and spec.name not in names:
            continue
        schema = spec.args_model.model_json_schema()
        schema.pop("title", None)
        description = (spec.args_model.__doc__ or spec.name).strip()
        schema.pop("description", None)
        out.append(
            {
                "type": "function",
                "function": {"name": spec.name, "description": description, "parameters": schema},
            }
        )
    return out


def canonical_args(tool: str, args: BaseModel) -> dict[str, Any]:
    data = args.model_dump(mode="json")
    if isinstance(args, IssueRefundArgs):
        data = {"order_id": args.order_id.strip().upper(), "amount_cents": to_cents(args.amount)}
    return data


_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def idempotency_key(session_id: str, tool: str, args: BaseModel) -> str:
    raw = f"{session_id}|{tool}|{json.dumps(canonical_args(tool, args), sort_keys=True)}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _err(code: str, message: str, retryable: bool = False) -> ToolError:
    return ToolError(code=code, retryable=retryable, message=message)


async def execute(name: str, raw_args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    t0 = time.perf_counter()

    def done(
        ok: bool, data: dict[str, Any] | None = None, error: ToolError | None = None, attempts: int = 1
    ) -> ToolResult:
        return ToolResult(
            ok=ok,
            data=data,
            error=error,
            attempts=attempts,
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )

    spec = REGISTRY.get(name)
    if spec is None:
        return done(False, error=_err("unknown_tool", f"No tool named {name}."))
    if name == "verify_customer" and isinstance(raw_args.get("email"), str):
        # Voice transcripts reach the model as "It's free.fiona@example.com."; it sometimes copies the words
        # around the address too, which failed validation and made the agent say it didn't get the email.
        found = _EMAIL.search(raw_args["email"])
        if found:
            raw_args = {**raw_args, "email": found.group(0)}
    try:
        args = spec.args_model.model_validate(raw_args)
    except ValidationError as e:
        if name == "verify_customer" and ctx.customer_text is not None:
            # A name passed as the email, or a non-4-digit PIN, means the customer hasn't given it yet.
            bad = {str(err["loc"][0]) for err in e.errors() if err["loc"]}
            missing = [label for field, label in (("email", "email"), ("pin", "PIN")) if field in bad]
            if missing:
                return done(
                    False,
                    data={"missing": missing},
                    error=_err(
                        "credentials_not_provided",
                        f"The customer has not provided a valid {' and '.join(missing)}. "
                        "Ask for it; never guess.",
                    ),
                )
        msg = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
        return done(False, error=_err("invalid_args", msg))

    if isinstance(args, VerifyCustomerArgs) and ctx.customer_text is not None:
        missing = missing_credentials(args.email, args.pin, session_text=ctx.customer_text)
        if missing:  # the model invented or reused a credential: reject WITHOUT using a PIN attempt
            return done(
                False,
                error=_err(
                    "credentials_not_provided",
                    f"The customer has not provided their {' and '.join(missing)} "
                    "in this conversation. Ask for it; never guess credentials.",
                ),
                data={"missing": missing},
            )

    key = idempotency_key(ctx.session_id, name, args) if spec.writes else ""
    if name == "issue_refund":
        existing = await impl.find_refund(ctx, key)
        if existing is not None:
            ctx.facts.pending_confirmation = None
            return done(True, data=existing)

    cid = ctx.facts.verified_customer_id
    if name == "issue_refund" and cid:
        # Fix #4: lock the customer row, then read → gate → insert in ONE transaction. A concurrent refund
        # for the same customer waits here and then sees the updated account (no double-spend of the cap,
        # the refundable remainder or the monthly limit).
        try:
            async with ctx.pool.acquire() as conn, conn.transaction():
                await conn.execute("SELECT 1 FROM customers WHERE id = $1 FOR UPDATE", cid)
                result = await _gate_and_run(name, spec, args, key, ctx, done, conn)
                if not result.ok and result.error and result.error.code == "tool_failure":
                    raise _Rollback(result)
                return result
        except _Rollback as rb:
            return rb.result
    return await _gate_and_run(name, spec, args, key, ctx, done, ctx.pool)


class _Rollback(Exception):
    def __init__(self, result: ToolResult) -> None:
        self.result = result


async def _gate_and_run(
    name: str,
    spec: ToolSpec,
    args: BaseModel,
    key: str,
    ctx: ToolContext,
    done: Callable[..., ToolResult],
    db: asyncpg.Pool | asyncpg.Connection,
) -> ToolResult:
    account = None
    if name == "issue_refund" and ctx.facts.verified_customer_id:
        account = await impl.load_account(db, ctx.facts.verified_customer_id)

    g = check(
        name, args, ctx.facts, ctx.rules, preemptive=ctx.preemptive, confirmed=ctx.confirmed, account=account
    )
    if not g.allowed:
        assert g.code and g.message
        if g.code == "needs_confirmation":
            ctx.facts.pending_confirmation = PendingAction(
                tool=name,
                args=args.model_dump(mode="json"),
                idempotency_key=key,
                proposed_turn_id=ctx.turn_id,
                proposed_turn_number=ctx.facts.turn_number,
                summary=_describe(name, args),
            )
            return done(
                False,
                data={"proposal": ctx.facts.pending_confirmation.summary},
                error=_err("needs_confirmation", g.message),
            )
        return done(False, error=_err(g.code, g.message))

    max_attempts = 1 if spec.writes else 2
    for attempt in range(1, max_attempts + 1):
        try:
            if ctx.chaos.consume("fail_next_tool"):
                raise TransientToolError("Injected failure (demo chaos).")
            call = spec.fn(ctx, args, key, db) if name == "issue_refund" else spec.fn(ctx, args)
            data = await asyncio.wait_for(call, timeout=ctx.timeout_s)
        except impl.VerificationFailed as e:
            return done(False, error=_err("verification_failed", str(e)), attempts=attempt)
        except (TransientToolError, TimeoutError, asyncpg.PostgresConnectionError, OSError) as e:
            if attempt < max_attempts:
                await asyncio.sleep(0.15)
                continue
            return done(
                False, error=_err("tool_failure", f"{name} failed: {e or type(e).__name__}"), attempts=attempt
            )
        if spec.writes:
            ctx.facts.pending_confirmation = None
        return done(True, data=data, attempts=attempt)
    raise AssertionError("unreachable")


def _describe(name: str, args: BaseModel) -> str:
    if isinstance(args, IssueRefundArgs):
        return f"Refund ${to_cents(args.amount) / 100:,.2f} on order {args.order_id.strip().upper()}"
    if isinstance(args, UpdateAccountFieldArgs):
        return f"Change {args.field} to '{args.value.strip()}'"
    return name
