"""Typed tool arguments, results and the per-session facts the gate reasons over."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, EmailStr, Field, field_validator

from core.config.rules import Tier

ReasonCode = Literal["low_confidence", "policy_block", "tool_failure", "customer_request", "locked_out"]


# ---------- tool arguments (the LLM sees these JSON schemas) ----------


class VerifyCustomerArgs(BaseModel):
    """Verify the customer's identity. Required before any account-specific help."""

    email: EmailStr = Field(description="Account email address")
    pin: str = Field(pattern=r"^\d{4}$", description="4-digit support PIN from Settings > Security")


class GetAccountOverviewArgs(BaseModel):
    """Get the verified customer's plan, contract status, orders and refundable amounts."""


class SearchPoliciesArgs(BaseModel):
    """Search the support knowledge base (policies and troubleshooting guides) for the customer's plan."""

    query: str = Field(min_length=1, max_length=300, description="What to look up, in plain words")


class IssueRefundArgs(BaseModel):
    """Refund an order. Propose the exact amount first; it runs only after the customer confirms."""

    order_id: str = Field(description="Order ID, e.g. ORD-1182")
    amount: str = Field(description="Refund amount in USD, e.g. '79.00'")
    reason: str = Field(min_length=1, max_length=300)

    @field_validator("amount", mode="before")
    @classmethod
    def _amount_to_str(cls, v: object) -> object:
        return str(v) if isinstance(v, int | float) else v


class UpdateAccountFieldArgs(BaseModel):
    """Update one account field: phone, address or notification_pref (email|sms). Requires confirmation."""

    field: str = Field(description="One of: phone, address, notification_pref")
    value: str = Field(max_length=200)


class CreateEscalationTicketArgs(BaseModel):
    """Hand the conversation to a human agent with a structured ticket."""

    reason_code: ReasonCode
    summary: str = Field(
        min_length=1, max_length=600, description="One-paragraph summary for the human agent"
    )


# ---------- session facts ----------


class PendingAction(BaseModel):
    tool: str
    args: dict[str, Any]
    idempotency_key: str
    proposed_turn_id: str
    proposed_turn_number: int = 0  # a proposal is valid only on the very next turn
    summary: str = ""


class SessionFacts(BaseModel):
    verified_customer_id: str | None = None
    verified_email: str | None = None  # one verified customer per session (identity lock)
    email_to_confirm: str | None = None  # voice: email read back, awaiting the customer's "yes"
    email_confirmed: str | None = None  # voice: email the customer confirmed after the read-back
    customer_name: str | None = None
    tier: Tier | None = None
    contract_status: str | None = None
    pin_attempts: int = 0
    policy_chunk_ids_seen: list[str] = Field(default_factory=list)
    pending_confirmation: PendingAction | None = None
    escalated: bool = False
    ticket_id: str | None = None
    turn_number: int = 0  # incremented at the start of every turn


# ---------- account snapshot (loaded from DB, consumed by the gate) ----------


class OrderRow(BaseModel):
    id: str
    product: str
    amount_cents: int
    purchased_at: datetime
    refunded_cents: int = 0


class AccountSnapshot(BaseModel):
    customer_id: str
    tier: Tier
    contract_status: str
    orders: list[OrderRow]
    refunds_last_30d: int

    @property
    def refunded_cents_by_order(self) -> dict[str, int]:
        return {o.id: o.refunded_cents for o in self.orders}

    def order(self, order_id: str) -> OrderRow | None:
        return next((o for o in self.orders if o.id.lower() == order_id.strip().lower()), None)


# ---------- results ----------


class ToolError(BaseModel):
    code: str
    retryable: bool
    message: str


class ToolResult(BaseModel):
    ok: bool
    data: dict[str, Any] | None = None
    error: ToolError | None = None
    duration_ms: int = 0
    attempts: int = 1
