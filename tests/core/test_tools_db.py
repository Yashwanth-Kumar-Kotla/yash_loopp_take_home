import uuid
from pathlib import Path

import asyncpg
import pytest

from core.chaos import ChaosFlags
from core.config.rules import load_rules
from core.rag.ingest import ingest
from core.rag.retriever import Retriever
from core.tools.registry import REGISTRY, ToolContext, execute, openai_tools
from core.tools.schemas import SessionFacts
from tests.core.test_retriever_db import POLICIES, HashEmbedder

RULES = load_rules(Path(__file__).resolve().parents[2] / "data" / "policy_rules.yaml")


async def make_ctx(pool: asyncpg.Pool, facts: SessionFacts | None = None, **kw: object) -> ToolContext:
    sid = await pool.fetchval("INSERT INTO sessions DEFAULT VALUES RETURNING id")
    emb = HashEmbedder()
    await ingest(pool, emb, POLICIES)
    base: dict[str, object] = dict(
        pool=pool,
        facts=facts or SessionFacts(),
        rules=RULES,
        session_id=str(sid),
        turn_id=str(uuid.uuid4()),
        preemptive=False,
        confirmed=False,
        chaos=ChaosFlags(),
        retriever=Retriever(pool, emb, 0.40, 0.70),
    )
    base.update(kw)
    return ToolContext(**base)  # type: ignore[arg-type]


async def verify_priya(ctx: ToolContext) -> None:
    r = await execute("verify_customer", {"email": "pro.priya@example.com", "pin": "2222"}, ctx)
    assert r.ok, r


def test_openai_tool_schemas() -> None:
    names = {t["function"]["name"] for t in openai_tools()}
    assert names == {
        "verify_customer",
        "get_account_overview",
        "search_policies",
        "issue_refund",
        "update_account_field",
        "create_escalation_ticket",
    }
    assert set(REGISTRY) == names


async def test_verify_sets_facts(pool: asyncpg.Pool) -> None:
    ctx = await make_ctx(pool)
    await verify_priya(ctx)
    assert ctx.facts.verified_customer_id == "CUS-002"
    assert (ctx.facts.tier, ctx.facts.contract_status) == ("pro", "active")


async def test_wrong_pin_counts_attempts_then_locks(pool: asyncpg.Pool) -> None:
    ctx = await make_ctx(pool)
    for i in range(3):
        r = await execute("verify_customer", {"email": "pro.priya@example.com", "pin": "0000"}, ctx)
        assert not r.ok and r.error and r.error.code == "verification_failed"
        assert ctx.facts.pin_attempts == i + 1
    r = await execute("verify_customer", {"email": "pro.priya@example.com", "pin": "2222"}, ctx)
    assert r.error and r.error.code == "locked_out"
    assert ctx.facts.verified_customer_id is None


async def test_invalid_args_is_structured_error(pool: asyncpg.Pool) -> None:
    ctx = await make_ctx(pool)
    r = await execute("verify_customer", {"email": "not-an-email", "pin": "12"}, ctx)
    assert not r.ok and r.error and r.error.code == "invalid_args" and r.error.retryable is False


async def test_refund_flow_proposes_then_commits_idempotently(pool: asyncpg.Pool) -> None:
    ctx = await make_ctx(pool)
    await verify_priya(ctx)
    s = await execute("search_policies", {"query": "refund limits pro plan"}, ctx)
    assert s.ok and any(cid.startswith("refunds#") for cid in ctx.facts.policy_chunk_ids_seen)

    args = {"order_id": "ORD-1182", "amount": "$79", "reason": "not using it"}
    proposal = await execute("issue_refund", args, ctx)
    assert proposal.error and proposal.error.code == "needs_confirmation"
    pending = ctx.facts.pending_confirmation
    assert pending is not None and pending.tool == "issue_refund"
    assert await pool.fetchval("SELECT count(*) FROM refunds") == 0

    ctx.confirmed = True
    r1 = await execute("issue_refund", args, ctx)
    r2 = await execute("issue_refund", args, ctx)  # retry / double "yes"
    assert r1.ok and r2.ok and r1.data and r2.data
    assert r1.data["refund_id"] == r2.data["refund_id"]
    assert r2.data["already_processed"] is True
    assert await pool.fetchval("SELECT count(*) FROM refunds") == 1
    assert ctx.facts.pending_confirmation is None


async def test_gate_block_is_reported(pool: asyncpg.Pool) -> None:
    ctx = await make_ctx(pool, confirmed=True)
    await verify_priya(ctx)
    await execute("search_policies", {"query": "refund policy"}, ctx)
    r = await execute("issue_refund", {"order_id": "ORD-1182", "amount": "500", "reason": "x"}, ctx)
    assert r.error and r.error.code == "over_cap" and r.error.retryable is False


async def test_read_tool_retry_once(pool: asyncpg.Pool) -> None:
    ctx = await make_ctx(pool, chaos=ChaosFlags(fail_next_tool=True))
    r = await execute("search_policies", {"query": "refund policy"}, ctx)
    assert r.ok
    assert r.attempts == 2


async def test_write_tool_not_retried(pool: asyncpg.Pool) -> None:
    ctx = await make_ctx(pool, confirmed=True)
    await verify_priya(ctx)
    await execute("search_policies", {"query": "refund policy"}, ctx)
    ctx.chaos = ChaosFlags(fail_next_tool=True)
    r = await execute("issue_refund", {"order_id": "ORD-1182", "amount": "79", "reason": "x"}, ctx)
    assert not r.ok and r.error and r.error.code == "tool_failure" and r.error.retryable is False
    assert r.attempts == 1
    assert await pool.fetchval("SELECT count(*) FROM refunds") == 0


async def test_update_field_persists(pool: asyncpg.Pool) -> None:
    ctx = await make_ctx(pool, confirmed=True)
    await verify_priya(ctx)
    r = await execute("update_account_field", {"field": "phone", "value": "+1-555-0199"}, ctx)
    assert r.ok
    fields = await pool.fetchval("SELECT account_fields FROM customers WHERE id = 'CUS-002'")
    assert fields["phone"] == "+1-555-0199"


async def test_escalation_ticket_created_with_priority(pool: asyncpg.Pool) -> None:
    ctx = await make_ctx(pool)
    await verify_priya(ctx)
    r = await execute(
        "create_escalation_ticket", {"reason_code": "policy_block", "summary": "wants $500 refund"}, ctx
    )
    assert r.ok and r.data and r.data["ticket_id"].startswith("T-")
    row = await pool.fetchrow("SELECT priority, customer_id FROM tickets WHERE id = $1", r.data["ticket_id"])
    assert row["priority"] == "normal" and row["customer_id"] == "CUS-002"
    assert ctx.facts.escalated is True


async def test_account_overview_lists_refundable(pool: asyncpg.Pool) -> None:
    ctx = await make_ctx(pool)
    await verify_priya(ctx)
    r = await execute("get_account_overview", {}, ctx)
    assert r.ok and r.data
    orders = {o["id"]: o for o in r.data["orders"]}
    assert orders["ORD-1182"]["refundable_cents"] == 7900
    assert orders["ORD-1101"]["refundable_cents"] == 0  # outside 30-day window
    assert "pin" not in str(r.data).lower()


@pytest.mark.parametrize("tool", ["issue_refund", "update_account_field"])
async def test_unverified_writes_blocked(pool: asyncpg.Pool, tool: str) -> None:
    ctx = await make_ctx(pool, confirmed=True)
    args = (
        {"order_id": "ORD-1182", "amount": "1", "reason": "x"}
        if tool == "issue_refund"
        else {"field": "phone", "value": "+1-555-0100"}
    )
    r = await execute(tool, args, ctx)
    assert r.error and r.error.code == "not_verified"


async def test_concurrent_different_refunds_cannot_exceed_limits(
    pool: asyncpg.Pool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix #4: two different refunds racing on one order ($60 + $50 > $79 refundable, and Pro allows
    1 refund per 30 days). Without a row lock both pass the gate before either inserts."""
    import asyncio

    base = await make_ctx(pool, confirmed=True)
    await verify_priya(base)
    await execute("search_policies", {"query": "refund policy"}, base)

    def clone() -> ToolContext:
        return ToolContext(
            pool=pool,
            facts=base.facts.model_copy(deep=True),
            rules=RULES,
            session_id=base.session_id,
            turn_id=str(uuid.uuid4()),
            preemptive=False,
            confirmed=True,
            chaos=ChaosFlags(),
            retriever=base.retriever,
        )

    # Force the worst interleaving: each request waits after reading the account until the other has
    # read it too. If reads can overlap, both see "$79 refundable, 0 refunds this month".
    from core.tools import impl

    real_load = impl.load_account
    barrier = asyncio.Barrier(2)

    async def slow_load(conn, customer_id):  # type: ignore[no-untyped-def]
        acct = await real_load(conn, customer_id)
        try:
            await asyncio.wait_for(barrier.wait(), timeout=0.5)
        except TimeoutError:
            pass  # the lock serialized us: the other request can't reach this point until we finish
        return acct

    monkeypatch.setattr(impl, "load_account", slow_load)
    results = await asyncio.gather(
        *[
            execute("issue_refund", {"order_id": "ORD-1182", "amount": amt, "reason": "race"}, clone())
            for amt in ("60", "50")
        ]
    )
    assert sum(r.ok for r in results) == 1
    loser = next(r for r in results if not r.ok)
    assert loser.error and loser.error.code in ("over_cap", "refund_frequency")
    assert await pool.fetchval("SELECT count(*) FROM refunds") == 1


async def test_escalation_ticket_deduplicated_per_session_and_reason(pool: asyncpg.Pool) -> None:
    """System-executed offer + model-initiated call (or a retry) must not open two tickets for one issue."""
    ctx = await make_ctx(pool)
    args = {"reason_code": "policy_block", "summary": "wants $500"}
    r1 = await execute("create_escalation_ticket", args, ctx)
    r2 = await execute("create_escalation_ticket", {**args, "summary": "same issue, reworded"}, ctx)
    assert r1.ok and r2.ok and r1.data and r2.data
    assert r2.data["ticket_id"] == r1.data["ticket_id"] and r2.data["already_open"] is True
    assert await pool.fetchval("SELECT count(*) FROM tickets") == 1
    r3 = await execute(
        "create_escalation_ticket", {"reason_code": "customer_request", "summary": "human"}, ctx
    )
    assert r3.data and r3.data["ticket_id"] != r1.data["ticket_id"]


async def test_overview_lists_recent_refunds_and_this_conversations_tickets(pool: asyncpg.Pool) -> None:
    ctx = await make_ctx(pool, confirmed=True)
    await verify_priya(ctx)
    await execute("search_policies", {"query": "refund policy"}, ctx)
    r = await execute("issue_refund", {"order_id": "ORD-1182", "amount": "79", "reason": "x"}, ctx)
    assert r.ok and r.data
    await execute("create_escalation_ticket", {"reason_code": "customer_request", "summary": "human"}, ctx)
    ov = await execute("get_account_overview", {}, ctx)
    assert ov.ok and ov.data
    assert ov.data["recent_refunds"][0]["refund_id"] == r.data["refund_id"]
    assert ov.data["recent_refunds"][0]["order_id"] == "ORD-1182"
    assert ov.data["recent_refunds"][0]["amount_cents"] == 7900
    assert [t["reason_code"] for t in ov.data["tickets_this_conversation"]] == ["customer_request"]


async def test_gate_blocks_verifying_a_different_customer() -> None:
    from core.tools.gate import check
    from core.tools.schemas import VerifyCustomerArgs

    facts = SessionFacts(verified_customer_id="CUS-002", verified_email="pro.priya@example.com")
    other = VerifyCustomerArgs(email="pro.expired.omar@example.com", pin="4444")
    same = VerifyCustomerArgs(email="PRO.Priya@example.com", pin="2222")
    r = check("verify_customer", other, facts, RULES, preemptive=False, confirmed=False, account=None)
    assert (r.allowed, r.code) == (False, "identity_locked")
    assert check(
        "verify_customer", same, facts, RULES, preemptive=False, confirmed=False, account=None
    ).allowed


async def test_invented_email_rejected_without_using_an_attempt(pool: asyncpg.Pool) -> None:
    ctx = await make_ctx(pool)
    ctx.customer_text = "I am Priya Patel and my PIN is 2222"
    r = await execute("verify_customer", {"email": "priya.patel@example.com", "pin": "2222"}, ctx)
    assert r.error and r.error.code == "credentials_not_provided"
    assert "email" in r.error.message
    assert ctx.facts.pin_attempts == 0


async def test_name_passed_as_email_is_reported_as_missing_email(pool: asyncpg.Pool) -> None:
    ctx = await make_ctx(pool)
    ctx.customer_text = "I am Priya Patel and my PIN is 2222"
    r = await execute("verify_customer", {"email": "Priya Patel", "pin": "2222"}, ctx)
    assert r.error and r.error.code == "credentials_not_provided"
    assert r.data == {"missing": ["email"]}
    assert ctx.facts.pin_attempts == 0
