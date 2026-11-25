from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from core.config.rules import load_rules
from core.tools.gate import check
from core.tools.schemas import (
    AccountSnapshot,
    CreateEscalationTicketArgs,
    GetAccountOverviewArgs,
    IssueRefundArgs,
    OrderRow,
    SearchPoliciesArgs,
    SessionFacts,
    UpdateAccountFieldArgs,
    VerifyCustomerArgs,
)

RULES = load_rules(Path(__file__).resolve().parents[2] / "data" / "policy_rules.yaml")
NOW = datetime.now(UTC)


def order(oid: str, cents: int, days_ago: int, refunded: int = 0) -> OrderRow:
    return OrderRow(
        id=oid,
        product="Pro plan - monthly",
        amount_cents=cents,
        purchased_at=NOW - timedelta(days=days_ago),
        refunded_cents=refunded,
    )


def priya(**kw: object) -> AccountSnapshot:
    base: dict[str, object] = dict(
        customer_id="CUS-002",
        tier="pro",
        contract_status="active",
        orders=[order("ORD-1182", 7900, 10), order("ORD-1101", 7900, 40)],
        refunds_last_30d=0,
    )
    base.update(kw)
    return AccountSnapshot.model_validate(base)


def verified(tier: str = "pro", status: str = "active", cid: str = "CUS-002", **kw: object) -> SessionFacts:
    data: dict[str, object] = dict(
        verified_customer_id=cid, tier=tier, contract_status=status, policy_chunk_ids_seen=["refunds#1"]
    )
    data.update(kw)
    return SessionFacts.model_validate(data)


def refund(amount: str = "$79", oid: str = "ORD-1182") -> IssueRefundArgs:
    return IssueRefundArgs(order_id=oid, amount=amount, reason="not using it")


def gate(
    tool: str,
    args: object,
    facts: SessionFacts,
    *,
    preemptive: bool = False,
    confirmed: bool = True,
    account: AccountSnapshot | None = None,
):  # type: ignore[no-untyped-def]
    return check(tool, args, facts, RULES, preemptive=preemptive, confirmed=confirmed, account=account)  # type: ignore[arg-type]


def test_unverified_blocks_account() -> None:
    r = gate("get_account_overview", GetAccountOverviewArgs(), SessionFacts())
    assert (r.allowed, r.code) == (False, "not_verified")


def test_search_allowed_unverified() -> None:
    assert gate("search_policies", SearchPoliciesArgs(query="refunds"), SessionFacts()).allowed


def test_pin_lockout_after_3() -> None:
    args = VerifyCustomerArgs(email="pro.priya@example.com", pin="0000")
    assert gate("verify_customer", args, SessionFacts(pin_attempts=2)).allowed
    r = gate("verify_customer", args, SessionFacts(pin_attempts=3))
    assert (r.allowed, r.code) == (False, "locked_out")


def test_refund_within_cap_allowed() -> None:
    r = gate("issue_refund", refund("$79"), verified(), account=priya())
    assert r.allowed, r


def test_refund_over_cap_by_one_cent() -> None:
    acct = priya(orders=[order("ORD-9", 20000, 5)])
    assert gate("issue_refund", refund("100.00", "ORD-9"), verified(), account=acct).allowed
    r = gate("issue_refund", refund("100.01", "ORD-9"), verified(), account=acct)
    assert (r.allowed, r.code) == (False, "over_cap")


def test_refund_cannot_exceed_remaining_on_order() -> None:
    acct = priya(orders=[order("ORD-1182", 7900, 10, refunded=5000)])
    r = gate("issue_refund", refund("30"), verified(), account=acct)
    assert (r.allowed, r.code) == (False, "over_cap")


def test_refund_needs_policy_retrieved() -> None:
    facts = verified(policy_chunk_ids_seen=["billing#2"])
    r = gate("issue_refund", refund(), facts, account=priya())
    assert (r.allowed, r.code) == (False, "policy_not_retrieved")


def test_refund_needs_confirmation() -> None:
    r = gate("issue_refund", refund(), verified(), confirmed=False, account=priya())
    assert (r.allowed, r.code) == (False, "needs_confirmation")


def test_preemptive_write_blocked() -> None:
    r = gate("issue_refund", refund(), verified(), preemptive=True, account=priya())
    assert (r.allowed, r.code) == (False, "preemptive_write_blocked")
    r2 = gate(
        "create_escalation_ticket",
        CreateEscalationTicketArgs(reason_code="customer_request", summary="x"),
        SessionFacts(),
        preemptive=True,
    )
    assert r2.code == "preemptive_write_blocked"
    assert gate("search_policies", SearchPoliciesArgs(query="q"), SessionFacts(), preemptive=True).allowed


def test_expired_contract_blocked() -> None:
    acct = priya(customer_id="CUS-004", contract_status="expired", orders=[order("ORD-4401", 7900, 5)])
    r = gate("issue_refund", refund(oid="ORD-4401"), verified(status="expired", cid="CUS-004"), account=acct)
    assert (r.allowed, r.code) == (False, "contract_inactive")


def test_suspended_blocked() -> None:
    acct = priya(customer_id="CUS-005", contract_status="suspended", orders=[order("ORD-5501", 7900, 3)])
    r = gate(
        "issue_refund", refund(oid="ORD-5501"), verified(status="suspended", cid="CUS-005"), account=acct
    )
    assert (r.allowed, r.code) == (False, "contract_inactive")


def test_free_tier_refund_over_cap() -> None:
    acct = AccountSnapshot(
        customer_id="CUS-001", tier="free", contract_status="active", orders=[], refunds_last_30d=0
    )
    r = gate("issue_refund", refund("1", "ORD-X"), verified(tier="free", cid="CUS-001"), account=acct)
    assert (r.allowed, r.code) == (False, "over_cap")


def test_order_not_owned() -> None:
    r = gate("issue_refund", refund(oid="ORD-2210"), verified(), account=priya())
    assert (r.allowed, r.code) == (False, "order_not_owned")


def test_outside_window() -> None:
    r = gate("issue_refund", refund(oid="ORD-1101"), verified(), account=priya())
    assert (r.allowed, r.code) == (False, "outside_window")


def test_refund_frequency() -> None:
    r = gate("issue_refund", refund(), verified(), account=priya(refunds_last_30d=1))
    assert (r.allowed, r.code) == (False, "refund_frequency")


def test_field_not_allowed() -> None:
    r = gate("update_account_field", UpdateAccountFieldArgs(field="email", value="x@y.com"), verified())
    assert (r.allowed, r.code) == (False, "field_not_allowed")


@pytest.mark.parametrize(
    ("field", "value", "ok"),
    [
        ("phone", "+1-555-0199", True),
        ("phone", "call me maybe", False),
        ("notification_pref", "sms", True),
        ("notification_pref", "pigeon", False),
        ("address", "12 Main St, Austin TX", True),
        ("address", "", False),
    ],
)
def test_field_value_validation(field: str, value: str, ok: bool) -> None:
    r = gate("update_account_field", UpdateAccountFieldArgs(field=field, value=value), verified())
    assert r.allowed is ok
    if not ok:
        assert r.code == "invalid_value"


def test_escalation_always_allowed_unverified() -> None:
    args = CreateEscalationTicketArgs(reason_code="low_confidence", summary="unclear question")
    assert gate("create_escalation_ticket", args, SessionFacts(), confirmed=False).allowed


def test_out_of_scope_is_not_a_ticket_reason() -> None:
    # Off-topic questions are declined, never escalated (spec §6.4 routing rule).
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        CreateEscalationTicketArgs(reason_code="out_of_scope", summary="weather question")  # type: ignore[arg-type]


# ------------------------------------------------------------ credential provenance (model can't invent them)


@pytest.mark.parametrize(
    ("said", "email", "pin", "missing"),
    [
        ("I'm pro.priya@example.com, PIN 2222", "pro.priya@example.com", "2222", []),
        ("I am Priya Patel and my PIN is 2222", "priya.patel@example.com", "2222", ["email"]),
        ("my email is PRO.PRIYA@example.com", "pro.priya@example.com", "2222", ["PIN"]),
        ("pro dot priya at example dot com, pin two two two two", "pro.priya@example.com", "2222", []),
        ("pro.priya@example.com and my code is 2 2 2 2", "pro.priya@example.com", "2222", []),
        ("nothing useful", "pro.priya@example.com", "2222", ["email", "PIN"]),
    ],
)
def test_missing_credentials(said: str, email: str, pin: str, missing: list[str]) -> None:
    from core.tools.gate import missing_credentials

    assert missing_credentials(email, pin, session_text=said) == missing


def test_used_pin_cannot_be_replayed_but_read_back_flow_works() -> None:
    from core.tools.gate import missing_credentials

    used = "I'm pro.priya@example.com, PIN ****\nsorry, try again"  # PIN scrubbed after the first attempt
    assert missing_credentials("pro.priya@example.com", "2222", session_text=used) == ["PIN"]
    read_back = "pro.priya@example.com pin 2222\nyes that's right"  # unused PIN from the previous turn
    assert missing_credentials("pro.priya@example.com", "2222", session_text=read_back) == []
