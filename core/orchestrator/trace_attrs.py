"""What the observability drawer shows for a step: a one-line tool summary, the prompt the model saw, and
token usage with its estimated cost."""

from typing import Any

from core.pricing import Pricing, Usage, cost_usd
from core.tools.schemas import ToolResult


def summarize_tool(name: str, r: ToolResult) -> str:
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


def prompt_snapshot(messages: list[dict[str, Any]], limit: int = 1500) -> list[dict[str, Any]]:
    """What the model saw this step (the tracer redacts it again before storing)."""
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


def usage_attrs(usage: Usage | None, pricing: Pricing) -> dict[str, Any]:
    if usage is None:
        return {}
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cached_tokens": usage.cached_tokens,
        "cost_usd": round(cost_usd(usage, pricing), 6),
    }
