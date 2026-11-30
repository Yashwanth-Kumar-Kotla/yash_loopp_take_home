"""Text the system speaks itself (not the model): amounts and order IDs said the way a person would, matching
what the voice prompt asks the model to do ("seventy-nine dollars", "O R D eleven eighty-two").
Also the two directions for emails: spoken → written for what the customer said, written → spoken for TTS."""

import re

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen"
).split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return f"{_ONES[hundreds]} hundred" + (f" {number_words(rest)}" if rest else "")
    for size, word in ((1_000_000, "million"), (1000, "thousand")):
        if n >= size:
            big, rest = divmod(n, size)
            return f"{number_words(big)} {word}" + (f" {number_words(rest)}" if rest else "")
    raise AssertionError("unreachable")


def spoken_dollars(cents: int) -> str:
    dollars, rest = divmod(cents, 100)
    said = f"{number_words(dollars)} dollar{'' if dollars == 1 else 's'}"
    if rest:
        said += f" and {number_words(rest)} cent{'' if rest == 1 else 's'}"
    return said


def spoken_order_id(order_id: str) -> str:
    prefix, _, digits = order_id.strip().upper().partition("-")
    letters = " ".join(prefix)
    if len(digits) == 4 and digits.isdigit():
        high, low = int(digits[:2]), digits[2:]
        if low == "00":
            tail = "hundred"
        elif low[0] == "0":
            tail = f"oh {_ONES[int(low[1])]}"
        else:
            tail = number_words(int(low))
        return f"{letters} {number_words(high)} {tail}"
    return f"{letters} {' '.join(_ONES[int(d)] for d in digits if d.isdigit())}".strip()


# "pro dot priya at example dot com" (as speech-to-text writes it) and half-formatted forms like
# "pro.priya at example.com". The domain must end in a dot-something, so "I'm at home" is left alone.
_WORD = r"[a-z0-9_+-]+"
_SPOKEN_EMAIL = re.compile(
    rf"\b({_WORD}(?:(?:\s+dot\s+|\.){_WORD})*)\s+at\s+({_WORD}(?:(?:\s+dot\s+|\.){_WORD})+)\b", re.IGNORECASE
)
_DOT = re.compile(r"\s+dot\s+", re.IGNORECASE)
_EMAIL = re.compile(r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b", re.IGNORECASE)
_REFUND_ID = re.compile(r"\bRF-([0-9a-f]{4,})\b", re.IGNORECASE)
_ORDER_ID = re.compile(r"\bORD-\d+\b", re.IGNORECASE)


def written_emails(text: str) -> str:
    """What the customer SAID → what the screen and the agent should see: "pro dot Priya at example dot com"
    → "pro.priya@example.com". Anything that isn't a complete address is left as heard."""

    def fix(m: re.Match[str]) -> str:
        return f"{_DOT.sub('.', m.group(1))}@{_DOT.sub('.', m.group(2))}".lower()

    return _SPOKEN_EMAIL.sub(fix, text)


def speakable(text: str) -> str:
    """What the screen shows → what text-to-speech should say. Emails as "pro dot priya at example dot com",
    order IDs as "O R D eleven eighty-two", and refund IDs (8 hex characters, unsayable) as "R F ending in
    8 7 2 2". The screen keeps the written forms."""

    def email(m: re.Match[str]) -> str:
        local, _, domain = m.group(0).lower().partition("@")
        return f"{local.replace('.', ' dot ')} at {domain.replace('.', ' dot ')}"

    text = _EMAIL.sub(email, text)
    text = _ORDER_ID.sub(lambda m: spoken_order_id(m.group(0)), text)
    return _REFUND_ID.sub(lambda m: "R F ending in " + " ".join(m.group(1)[-4:]), text)


# A turn that ENDS on half an address ("…pro dot pia.", "…pro.priya"), so "my files on dropbox dot com won't
# sync" is a normal sentence.
_PARTIAL_AT_END = re.compile(r"\b[a-z0-9_+-]+(?:(?:\.|\s+dot\s+)[a-z0-9_+-]+)+[.,!?]?\s*$", re.IGNORECASE)
_PIN_OPEN = re.compile(r"\bpin\s+(?:number\s+)?is\s*(?:\d[\s,.-]*){0,3}[.,!?]?\s*$", re.IGNORECASE)


def dictation_unfinished(text: str, *, asked_for_email: bool = False) -> bool:
    """The customer paused in the middle of spelling an email or PIN, and end-of-turn detection took the pause
    as the end ("My email is pro dot pia." then "at example dot com"). True when the text (emails already
    written) ends on an address with no @ yet while talking about an email (or right after the agent asked
    for one), or ends on "my PIN is" with fewer than four digits."""
    about_email = asked_for_email or bool(re.search(r"\be-?mail\b", text, re.IGNORECASE))
    if "@" not in text and about_email and _PARTIAL_AT_END.search(text):
        return True
    return bool(_PIN_OPEN.search(text))
