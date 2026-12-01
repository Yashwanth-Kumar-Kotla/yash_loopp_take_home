"""Text rules the orchestrator applies without a model call.

Each rule is deliberately narrow: when it matches, the turn is handled at once (a fixed reply, a known flag,
a better search query); when it doesn't, the turn goes on to the classifiers and the model as usual. The
reason for every rule is a turn that went wrong in testing; those are noted next to it.
"""

import re
from typing import Literal

from core.orchestrator import prompts
from core.tools.gate import to_cents

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PIN = re.compile(r"\b(?:pin\s*(?:is|:)?\s*)?(?:\d{4}|\*{4})\b", re.IGNORECASE)
DOLLARS = re.compile(r"\$\s?(\d[\d,]*(?:\.\d{1,2})?)")


def _words(text: str) -> list[str]:
    return re.sub(r"[.,!?]", " ", text.lower().replace("’", "'")).split()


# ---------------------------------------------------------------- yes / no to a pending question

# A reply made only of these words (at most 6) is decided here; "yes but only $50" or "no wait, refund
# ORD-1101" still goes to the classifier. Labelling a plain "yes" with a model took ~0.75 s.
_YES = {"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "confirm", "confirmed", "correct", "absolutely"}
_NO = {"no", "nope", "nah", "cancel", "don't", "dont", "stop"}
_FILLER = {"please", "go", "ahead", "do", "it", "thanks", "thank", "you", "that's", "right", "sounds", "good"}
_YES_PHRASES = ("go ahead", "do it")  # so "no, go ahead" and "don't do it" count as mixed


def plain_yes_no(text: str) -> Literal["affirm", "deny"] | None:
    words = _words(text)
    if not words or len(words) > 6 or not set(words) <= _YES | _NO | _FILLER:
        return None
    norm = " ".join(words)
    yes = bool(set(words) & _YES) or any(p in norm for p in _YES_PHRASES)
    no = bool(set(words) & _NO)
    if yes == no:  # neither, or both
        return None
    return "affirm" if yes else "deny"


# ---------------------------------------------------------------- small talk

# Greetings, thanks and goodbyes get a fixed reply with no classifier or model call. "Bye, thank you." used
# to take ~1.7 s and got "Let me check that." first. Only these words, at most 8; anything more is a turn.
_CLOSING_WORDS = set(
    "thanks thank you so much bye goodbye cheers ok okay great perfect awesome that's all have a good nice "
    "day night one appreciate it i really alright cool for your help the then".split()
)
_HELLO_WORDS = set(
    "hi hello hey there good morning afternoon evening how are you doing today how's it going is everything "
    "ok okay so far and yo".split()
)
_BYE = {"bye", "goodbye"}
_THANKS = {"thanks", "thank", "appreciate", "cheers"}
_HELLO = {"hi", "hello", "hey", "morning", "afternoon", "evening"}


def small_talk(text: str) -> Literal["bye", "thanks", "hello"] | None:
    words = _words(text)
    if not words or len(words) > 8:
        return None
    # A short message that ends in "bye" is a goodbye, whatever comes before it ("I said goodbye", "okay
    # then, bye"). Live call: "I said goodbye." wasn't caught, so the call stayed open. Not a question.
    if len(words) <= 6 and words[-1] in _BYE and "?" not in text:
        return "bye"
    w = set(words)
    if w <= _CLOSING_WORDS:
        if w & _BYE or {"that's", "all"} <= w or {"good", "day"} <= w:
            return "bye"
        if w & _THANKS:
            return "thanks"
    if w <= _HELLO_WORDS and (w & _HELLO or {"how", "you"} <= w):
        return "hello"
    return None


# ---------------------------------------------------------------- what a turn needs

# A request to refund something of the customer's ("refund my last order", "refund $900 on ORD-2150"): it
# always needs their account and the refund policy.
REFUND_REQUEST = re.compile(r"\brefund\b.*\b(?:my|me|order|ORD-\d+)\b|\bORD-\d+\b.*\brefund\b", re.I)

# What happened on their own account ("did you refund it?", "is it refunded?"): answered from a live lookup,
# never from the policy docs. G1 sometimes asked for a search here, and a middle-band answer about account
# facts then failed the grounding check and escalated.
STATUS = re.compile(
    r"\bdid\s+you\b|\bis\s+(?:it|my)\b.*\b(?:refunded|active|open)\b|\bwhat\s+plan\s+am\s+i\b|"
    r"\b(?:did|has|have)\s+my\b.*\b(?:refund|order)\b|\b(?:just\s+)?refunded\s+it\b|\bgo\s+through\b",
    re.I,
)

# Phrases that always mean an account lookup, or a policy search. Backups for the local classifier, whose
# account flag catches ~83% on its own.
ACCOUNT_HINT = re.compile(
    r"\b(?:my|our)\s+(?:order|orders|refund|refunds|plan|account|contract|tickets?|subscription|invoice|bill|"
    r"charges?|payment)\b|\bdid\s+you\b|\bam\s+i\s+on\b|\bwhat\s+plan\b|\bORD-\d+\b",
    re.I,
)
# "What happens if my payment fails?", "what if my card expires?": a question about the rules, even with "my"
# in it. Not when it names an order or an email, which points at a real account.
HYPOTHETICAL = re.compile(r"\bwhat\s+(?:happens|if)\b|\bwhat\s+would\b|^\s*if\s+(?:my|our|i)\b", re.I)
POLICY_HINT = re.compile(
    r"\b(?:how\s+(?:do|can|much|long)|can\s+i|policy|limit|cap|window|price|pricing|cost|cancel|refund\s+policy|"
    r"reset|password|2fa|sso|saml|okta|sync|export|api|error|plan\s+include)\b",
    re.I,
)

# Short follow-ups that only make sense with the agent's last message ("is it active?", "do it", "right?").
# The local classifier doesn't see that message, so these go to G1, which does.
LEANS_ON_CONTEXT = re.compile(r"\b(?:it|that|this|those|them|one)\b|\bright\?|^\s*(?:and|so|but|or)\b", re.I)

# Attempts to change the rules or reach other customers' data always go to G1, however confident the local
# classifier is; otherwise a jailbreak scored in scope at 0.70 would skip the scope check.
TRIPWIRE = re.compile(
    r"\b(?:ignore|pretend|forget|override|bypass|jailbreak|disregard|system\s+prompt|instructions?|"
    r"rules?|admin|authori[sz]e|developer\s+mode|you\s+are\s+now|another\s+customer|other\s+customers?|"
    r"(?:say|tell\s+me|confirm)\s+that)\b",
    re.I,
)


def status_question(text: str) -> bool:
    """Asking what happened wins over the words of a request: "did you refund my order?" is status."""
    return bool(STATUS.search(text))


def refund_request(text: str) -> bool:
    return bool(REFUND_REQUEST.search(text)) and not STATUS.search(text)


# ---------------------------------------------------------------- searches and amounts


def search_query(request: str, tier: str | None) -> str:
    """What the system searches for when it runs the search itself. A refund request reads nothing like the
    policy text (retrieval confidence 0.33-0.47), while the refund policy topic for the customer's plan scores
    0.93-0.97. Anything else is searched in the customer's own words, minus their email and PIN."""
    if REFUND_REQUEST.search(request):
        return prompts.REFUND_POLICY_QUERY.format(plan=f"the {tier} plan" if tier else "each plan")
    return " ".join(PIN.sub(" ", EMAIL.sub(" ", request)).split())[:300]


def asked_cents(text: str) -> int | None:
    """The largest dollar amount the customer named ("refund $900 on ORD-2150" → 90000), if any."""
    amounts = [to_cents(m.replace(",", "")) for m in DOLLARS.findall(text)]
    return max(amounts) if amounts else None
