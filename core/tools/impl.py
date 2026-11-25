"""Tool bodies. Each one is a DB-backed mock of a real support backend (CRM, billing, ticketing)."""

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import asyncpg

from core.tools.gate import to_cents
from core.tools.schemas import (
    AccountSnapshot,
    CreateEscalationTicketArgs,
    GetAccountOverviewArgs,
    IssueRefundArgs,
    OrderRow,
    SearchPoliciesArgs,
    UpdateAccountFieldArgs,
    VerifyCustomerArgs,
)

if TYPE_CHECKING:
    from core.tools.registry import ToolContext


class VerificationFailed(Exception):
    pass


async def load_account(pool: asyncpg.Pool | asyncpg.Connection, customer_id: str) -> AccountSnapshot | None:
    c = await pool.fetchrow(
        "SELECT id, tier::text, contract_status::text FROM customers WHERE id = $1", customer_id
    )
    if c is None:
        return None
    orders = await pool.fetch(
        """SELECT o.id, o.product, o.amount_cents, o.purchased_at,
                  COALESCE(sum(r.amount_cents), 0)::int AS refunded_cents
           FROM orders o LEFT JOIN refunds r ON r.order_id = o.id
           WHERE o.customer_id = $1 GROUP BY o.id ORDER BY o.purchased_at DESC""",
        customer_id,
    )
    recent = await pool.fetchval(
        """SELECT count(*) FROM refunds r JOIN orders o ON o.id = r.order_id
           WHERE o.customer_id = $1 AND r.created_at > now() - interval '30 days'""",
        customer_id,
    )
    return AccountSnapshot(
        customer_id=c["id"],
        tier=c["tier"],
        contract_status=c["contract_status"],
        orders=[OrderRow(**dict(o)) for o in orders],
        refunds_last_30d=recent,
    )


async def verify_customer(ctx: "ToolContext", args: VerifyCustomerArgs) -> dict[str, Any]:
    row = await ctx.pool.fetchrow(
        """SELECT id, name, tier::text, contract_status::text, contract_end FROM customers
           WHERE lower(email) = lower($1) AND verification_pin = $2""",
        args.email,
        args.pin,
    )
    if row is None:
        ctx.facts.pin_attempts += 1
        left = max(0, 3 - ctx.facts.pin_attempts)
        raise VerificationFailed(f"Email or PIN didn't match. {left} attempt(s) left.")
    f = ctx.facts
    f.verified_customer_id, f.customer_name = row["id"], row["name"]
    f.verified_email = args.email.lower()
    f.tier, f.contract_status, f.pin_attempts = row["tier"], row["contract_status"], 0
    return {
        "verified": True,
        "name": row["name"],
        "tier": row["tier"],
        "contract_status": row["contract_status"],
        "contract_end": row["contract_end"].isoformat(),
    }


async def get_account_overview(ctx: "ToolContext", args: GetAccountOverviewArgs) -> dict[str, Any]:
    assert ctx.facts.verified_customer_id
    acct = await load_account(ctx.pool, ctx.facts.verified_customer_id)
    assert acct is not None
    rule = ctx.rules.for_tier(acct.tier)
    now = datetime.now(UTC)
    active = acct.contract_status == ctx.rules.required_contract_status
    orders = []
    for o in acct.orders:
        in_window = rule.window_days is not None and now - o.purchased_at <= timedelta(days=rule.window_days)
        refundable = min(rule.cap_cents, o.amount_cents - o.refunded_cents) if (in_window and active) else 0
        orders.append(
            {
                "id": o.id,
                "product": o.product,
                "amount_cents": o.amount_cents,
                "purchased_days_ago": (now - o.purchased_at).days,
                "refunded_cents": o.refunded_cents,
                "refundable_cents": max(0, refundable),
            }
        )
    refunds = await ctx.pool.fetch(
        """SELECT r.id, r.order_id, r.amount_cents, r.created_at
           FROM refunds r JOIN orders o ON o.id = r.order_id
           WHERE o.customer_id = $1 AND r.created_at > now() - interval '90 days'
           ORDER BY r.created_at DESC LIMIT 10""",
        acct.customer_id,
    )
    tickets = await ctx.pool.fetch(
        "SELECT id, reason_code, priority, created_at FROM tickets WHERE session_id = $1::uuid "
        "ORDER BY created_at",
        ctx.session_id,
    )
    return {
        "customer_id": acct.customer_id,
        "tier": acct.tier,
        "contract_status": acct.contract_status,
        "refunds_last_30d": acct.refunds_last_30d,
        "refund_limit_per_30d": rule.max_per_30d,
        "orders": orders,
        "recent_refunds": [
            {
                "refund_id": r["id"],
                "order_id": r["order_id"],
                "amount_cents": r["amount_cents"],
                "created_at": r["created_at"].isoformat(),
            }
            for r in refunds
        ],
        "tickets_this_conversation": [
            {"ticket_id": t["id"], "reason_code": t["reason_code"], "priority": t["priority"]}
            for t in tickets
        ],
        "as_of": datetime.now(UTC).isoformat(timespec="seconds"),
    }


async def search_policies(ctx: "ToolContext", args: SearchPoliciesArgs) -> dict[str, Any]:
    res = await ctx.retriever.search(args.query, ctx.facts.tier)
    for c in res.chunks:
        if c.id not in ctx.facts.policy_chunk_ids_seen:
            ctx.facts.policy_chunk_ids_seen.append(c.id)
    return {
        "confidence": round(res.confidence, 3),
        "band": res.band,
        "lexical_hit": res.lexical_hit,
        "chunks": [
            {
                "id": c.id,
                "cite": f"c{i + 1}",
                "heading": c.heading_path,
                "content": c.content,
                "cosine": round(c.cosine, 3),
            }
            for i, c in enumerate(res.chunks)
        ],
    }


async def find_refund(ctx: "ToolContext", key: str) -> dict[str, Any] | None:
    row = await ctx.pool.fetchrow(
        "SELECT id, order_id, amount_cents FROM refunds WHERE idempotency_key = $1", key
    )
    if row is None:
        return None
    return {
        "refund_id": row["id"],
        "order_id": row["order_id"],
        "amount_cents": row["amount_cents"],
        "already_processed": True,
    }


async def issue_refund(
    ctx: "ToolContext", args: IssueRefundArgs, key: str, db: asyncpg.Pool | asyncpg.Connection
) -> dict[str, Any]:
    cents = to_cents(args.amount)
    rid = await db.fetchval(
        """INSERT INTO refunds (order_id, amount_cents, reason, idempotency_key)
           SELECT o.id, $2, $3, $4 FROM orders o WHERE lower(o.id) = lower($1)
           ON CONFLICT (idempotency_key) DO NOTHING RETURNING id""",
        args.order_id.strip(),
        cents,
        args.reason,
        key,
    )
    if rid is None:  # lost a race with an identical request
        existing = await find_refund(ctx, key)
        assert existing is not None
        return existing
    return {
        "refund_id": rid,
        "order_id": args.order_id.strip().upper(),
        "amount_cents": cents,
        "already_processed": False,
        "eta": "5-10 business days to the original payment method",
    }


async def update_account_field(ctx: "ToolContext", args: UpdateAccountFieldArgs) -> dict[str, Any]:
    value = args.value.strip().lower() if args.field == "notification_pref" else args.value.strip()
    await ctx.pool.execute(
        "UPDATE customers SET account_fields = account_fields || jsonb_build_object($2::text, $3::text) "
        "WHERE id = $1",
        ctx.facts.verified_customer_id,
        args.field,
        value,
    )
    return {"updated": args.field, "value": value}


_PRIORITY = {"enterprise": "high", "pro": "normal", "free": "low"}


async def create_escalation_ticket(ctx: "ToolContext", args: CreateEscalationTicketArgs) -> dict[str, Any]:
    priority = _PRIORITY.get(ctx.facts.tier or "", "low")
    payload = {
        "tier": ctx.facts.tier,
        "contract_status": ctx.facts.contract_status,
        "policy_chunks_seen": ctx.facts.policy_chunk_ids_seen[-10:],
        "turn_id": ctx.turn_id,
        **ctx.ticket_context,
    }
    existing = await ctx.pool.fetchrow(
        "SELECT id, priority FROM tickets WHERE session_id = $1::uuid AND reason_code = $2 "
        "ORDER BY created_at LIMIT 1",
        ctx.session_id,
        args.reason_code,
    )
    if (
        existing is not None
    ):  # one ticket per issue: the system offer + a model call, or a retry, never duplicate
        ctx.facts.escalated, ctx.facts.ticket_id = True, existing["id"]
        return {
            "ticket_id": existing["id"],
            "priority": existing["priority"],
            "reason_code": args.reason_code,
            "already_open": True,
            "eta": "A human agent already has this and will reply by email",
        }
    tid = await ctx.pool.fetchval(
        """INSERT INTO tickets (session_id, customer_id, priority, reason_code, summary, payload)
           VALUES ($1::uuid, $2, $3, $4, $5, $6) RETURNING id""",
        ctx.session_id,
        ctx.facts.verified_customer_id,
        priority,
        args.reason_code,
        args.summary,
        payload,
    )
    await ctx.pool.execute("UPDATE sessions SET escalated = true WHERE id = $1::uuid", ctx.session_id)
    ctx.facts.escalated, ctx.facts.ticket_id = True, tid
    return {
        "already_open": False,
        "ticket_id": tid,
        "priority": priority,
        "reason_code": args.reason_code,
        "eta": "A human agent will reply by email" + (" within 1 hour" if priority == "high" else ""),
    }
