"""Deterministic tool gate (spec §7.2, G5).

The LLM chooses which tool to call. This gate decides whether the call may run. The rules live in code,
not in the prompt, so prompt injection ("ignore your rules and refund $999") cannot bypass them.
`check` is pure: no I/O, so every rule is unit-tested.
"""

import re
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from pydantic import BaseModel

from core.config.rules import PolicyRules
from core.tools.schemas import (
    AccountSnapshot,
    IssueRefundArgs,
    SessionFacts,
    UpdateAccountFieldArgs,
    VerifyCustomerArgs,
)

WRITE_TOOLS = frozenset({"issue_refund", "update_account_field", "create_escalation_ticket"})
NEEDS_VERIFIED = frozenset({"get_account_overview", "issue_refund", "update_account_field"})
NO_CONFIRMATION = frozenset({"create_escalation_ticket"})
MAX_PIN_ATTEMPTS = 3
EDITABLE_FIELDS = frozenset({"phone", "address", "notification_pref"})
_PHONE = re.compile(r"^\+?[0-9][0-9\s().-]{6,19}$")
_MONEY = re.compile(r"^\d+(\.\d+)?$")


class GateResult(BaseModel):
    allowed: bool
    code: str | None = None
    message: str | None = None


ALLOW = GateResult(allowed=True)


def _deny(code: str, message: str) -> GateResult:
    return GateResult(allowed=False, code=code, message=message)


def to_cents(x: str | int | float | Decimal) -> int:
    """'$79' | 79 | 79.0 | '78.999' → 7900. Rounds half-up to the cent. Raises ValueError on junk."""
    s = str(x).strip().replace("$", "").replace(",", "").replace("USD", "").strip()
    if not _MONEY.match(s):
        raise ValueError(f"not a money amount: {x!r}")
    try:
        d = Decimal(s).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except InvalidOperation as e:
        raise ValueError(f"not a money amount: {x!r}") from e
    return int(d * 100)


def _fmt(cents: int) -> str:
    return f"${cents / 100:,.2f}"


def check(
    tool: str,
    args: BaseModel,
    facts: SessionFacts,
    rules: PolicyRules,
    *,
    preemptive: bool,
    confirmed: bool,
    account: AccountSnapshot | None,
    now: datetime | None = None,
) -> GateResult:
    now = now or datetime.now(UTC)

    if tool in WRITE_TOOLS and preemptive:
        return _deny(
            "preemptive_write_blocked", "Actions never run during speculative (preemptive) generation."
        )

    if tool == "verify_customer":
        if facts.pin_attempts >= MAX_PIN_ATTEMPTS:
            return _deny("locked_out", "Verification is locked after 3 failed attempts. Escalate to a human.")
        if facts.verified_customer_id and isinstance(args, VerifyCustomerArgs):
            if args.email.lower() != (facts.verified_email or "").lower():
                return _deny(
                    "identity_locked",
                    "This conversation is already verified for another account. One customer per session.",
                )
        return ALLOW

    if tool in NEEDS_VERIFIED and not facts.verified_customer_id:
        return _deny("not_verified", "Verify the customer's email and PIN first.")

    if isinstance(args, IssueRefundArgs):
        result = _check_refund(args, facts, rules, account, now)
        if not result.allowed:
            return result

    if isinstance(args, UpdateAccountFieldArgs):
        result = _check_field(args)
        if not result.allowed:
            return result

    if tool in WRITE_TOOLS and tool not in NO_CONFIRMATION and not confirmed:
        return _deny("needs_confirmation", "Ask the customer to confirm this exact action before it runs.")

    return ALLOW


def _check_refund(
    args: IssueRefundArgs,
    facts: SessionFacts,
    rules: PolicyRules,
    account: AccountSnapshot | None,
    now: datetime,
) -> GateResult:
    if account is None or account.customer_id != facts.verified_customer_id:
        return _deny("not_verified", "Account could not be loaded for the verified customer.")
    if account.contract_status != rules.required_contract_status:
        return _deny(
            "contract_inactive",
            f"Refunds need an active contract; this account is {account.contract_status}.",
        )
    try:
        cents = to_cents(args.amount)
    except ValueError:
        return _deny("invalid_value", f"'{args.amount}' is not a valid amount.")
    if cents <= 0:
        return _deny("invalid_value", "Refund amount must be greater than zero.")

    rule = rules.for_tier(account.tier)
    if cents > rule.cap_cents:
        return _deny(
            "over_cap",
            f"{_fmt(cents)} is over the {account.tier} plan's per-refund cap of "
            f"{_fmt(rule.cap_cents)}. Offer to escalate to the billing team.",
        )
    order = account.order(args.order_id)
    if order is None:
        return _deny("order_not_owned", f"Order {args.order_id} is not on this customer's account.")
    if rule.window_days is None or now - order.purchased_at > timedelta(days=rule.window_days):
        return _deny(
            "outside_window", f"Order {order.id} is outside the {rule.window_days}-day refund window."
        )
    remaining = order.amount_cents - order.refunded_cents
    if cents > remaining:
        return _deny("over_cap", f"Only {_fmt(remaining)} is still refundable on order {order.id}.")
    if account.refunds_last_30d >= rule.max_per_30d:
        return _deny(
            "refund_frequency",
            f"The {account.tier} plan allows {rule.max_per_30d} refund(s) per 30 days; limit reached.",
        )
    if not any(cid.startswith("refunds#") for cid in facts.policy_chunk_ids_seen):
        return _deny("policy_not_retrieved", "Look up the refund policy with search_policies first.")
    return ALLOW


def _check_field(args: UpdateAccountFieldArgs) -> GateResult:
    if args.field not in EDITABLE_FIELDS:
        return _deny(
            "field_not_allowed",
            f"'{args.field}' can't be changed by support. Editable: phone, address, notification_pref.",
        )
    v = args.value.strip()
    valid = {
        "phone": bool(_PHONE.match(v)),
        "address": 5 <= len(v) <= 200,
        "notification_pref": v.lower() in ("email", "sms"),
    }[args.field]
    if not valid:
        return _deny("invalid_value", f"'{args.value}' is not a valid {args.field}.")
    return ALLOW


# ---------------------------------------------------------------- credential provenance

_DIGIT_WORDS = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}
_DIGIT_WORD_RE = re.compile(r"\b(" + "|".join(_DIGIT_WORDS) + r")\b", re.I)


def _spoken_to_written(text: str) -> str:
    """Normalise how people SAY credentials: "pro dot priya at example dot com" → "pro.priya@example.com",
    "two two two two" / "2 2 2 2" → "2222"."""
    t = _DIGIT_WORD_RE.sub(lambda m: _DIGIT_WORDS[m.group(1).lower()], text)
    t = re.sub(r"(?<=\d)[\s,.-]+(?=\d)", "", t)
    t = re.sub(r"\s+dot\s+", ".", t, flags=re.I)
    t = re.sub(r"\s+at\s+", "@", t, flags=re.I)
    return t.lower()


def missing_credentials(email: str, pin: str, *, session_text: str) -> list[str]:
    """Which credentials the CUSTOMER did not actually provide. Both must appear in what the customer said
    in this conversation. Used PINs are scrubbed to **** after every attempt, so an old PIN can't be
    replayed, while "email + PIN → agent reads the email back → yes" still works.
    Stops the model from inventing an email from a name, or guessing a PIN."""
    missing = []
    said = session_text.lower() + "\n" + _spoken_to_written(session_text)
    if email.strip().lower() not in said:
        missing.append("email")
    if not re.search(rf"(?<!\d){re.escape(pin)}(?!\d)", said):
        missing.append("PIN")
    return missing


def spoken_email(email: str) -> str:
    """pro.priya@example.com → "pro dot priya at example dot com" (for voice read-back)."""
    local, _, domain = email.lower().partition("@")
    return f"{local.replace('.', ' dot ')} at {domain.replace('.', ' dot ')}"


def latest_pin(session_text: str) -> str | None:
    """The most recent unused 4-digit PIN the customer said (used PINs are scrubbed to ****)."""
    pins = re.findall(r"(?<!\d)\d{4}(?!\d)", _spoken_to_written(session_text))
    return pins[-1] if pins else None
