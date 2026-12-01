"""Fixed replies: the turns the system answers itself instead of the model.

Fixed copy can't drift, can't be talked out of, and costs no model call. It covers declines, small talk,
"who are you", the confirmation question for a proposed refund (worded from the policy gate's own proposal,
so it always matches what will run), and why the agent can't answer an account question yet.
"""

from typing import Literal

from core.orchestrator import prompts
from core.orchestrator.speech import spoken_dollars, spoken_order_id
from core.tools.gate import to_cents
from core.tools.schemas import PendingAction


def small_talk(kind: Literal["bye", "thanks", "hello"], voice: bool) -> str:
    return {
        ("bye", False): prompts.GOODBYE_TEXT,
        ("bye", True): prompts.GOODBYE_VOICE,
        ("thanks", False): prompts.THANKS_TEXT,
        ("thanks", True): prompts.THANKS_VOICE,
        ("hello", False): prompts.HELLO_TEXT,
        ("hello", True): prompts.HELLO_VOICE,
    }[(kind, voice)]


def for_intent(intent: str, voice: bool) -> str | None:
    """Intents answered without the model: off topic, abusive, "who are you", call-quality trouble."""
    copy = {
        "out_of_scope": (prompts.DECLINE_TEXT, prompts.DECLINE_VOICE),
        "abusive": (prompts.ABUSE_TEXT, prompts.ABUSE_VOICE),
        "assistant_identity": (prompts.IDENTITY_TEXT, prompts.IDENTITY_VOICE),
        "audio_issue": (prompts.REPAIR_TEXT, prompts.REPAIR_VOICE),
    }.get(intent)
    return None if copy is None else copy[voice]


def confirmation(proposal: PendingAction, *, voice: bool, asked_cents: int | None) -> str:
    """Asks for the yes with the gate's exact action. If the customer named more than the gate allowed, both
    amounts are said, so "$500" never sounds like a misheard "$900". Voice says amounts and order IDs the way
    a person would ("seventy-nine dollars", "O R D eleven eighty-two")."""
    cents = to_cents(str(proposal.args["amount"])) if proposal.tool == "issue_refund" else None
    partial = cents is not None and asked_cents is not None and asked_cents > cents
    if voice:
        action = proposal.summary
        if cents is not None:
            action = (
                f"refund {spoken_dollars(cents)} on order {spoken_order_id(str(proposal.args['order_id']))}"
            )
        if partial and asked_cents is not None:
            return prompts.CONFIRM_PARTIAL_VOICE.format(asked=spoken_dollars(asked_cents), action=action)
        return prompts.CONFIRM_VOICE.format(action=action)
    if partial and asked_cents is not None:
        return prompts.CONFIRM_PARTIAL_TEXT.format(
            asked=f"${asked_cents / 100:,.2f}", action=proposal.summary
        )
    return prompts.CONFIRM_TEXT.format(action=proposal.summary)


def cannot_answer_yet(
    *,
    voice: bool,
    missing: list[str],
    attempts_left: int | None,
    failed_email: str | None,
    given: frozenset[str] = frozenset(),
) -> str:
    """Exactly why an account question can't be answered: a missing credential, a failed match (naming the
    email that was heard, so a misheard one can be corrected), or not verified yet."""
    if missing:
        tpl = prompts.MISSING_CREDENTIALS_VOICE if voice else prompts.MISSING_CREDENTIALS_TEXT
        return tpl.format(what=" and ".join(missing))
    if attempts_left is not None:
        tpl = prompts.VERIFY_FAILED_VOICE if voice else prompts.VERIFY_FAILED_TEXT
        return tpl.format(left=attempts_left, email=failed_email or "that email")
    if given == {"email"}:
        return prompts.ASK_FOR_PIN_VOICE if voice else prompts.ASK_FOR_PIN_TEXT
    if given == {"PIN"}:
        return prompts.ASK_FOR_EMAIL_VOICE if voice else prompts.ASK_FOR_EMAIL_TEXT
    return prompts.VERIFY_FOR_ACCOUNT_VOICE if voice else prompts.VERIFY_FOR_ACCOUNT_TEXT
