"""PII redaction applied to every span before it leaves the process (spec §9).
Emails → first letter + *** @domain; any 'pin' key dropped; 4-digit runs after the word 'pin' masked."""

import re
from typing import Any

_EMAIL = re.compile(r"\b([A-Za-z0-9])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_PIN_TEXT = re.compile(r"(?i)(\bpin\b[^0-9]{0,15})\d{4}\b")
_SECRET_KEYS = {"pin", "verification_pin", "password", "token", "api_key"}


def _text(s: str) -> str:
    return _PIN_TEXT.sub(r"\1****", _EMAIL.sub(r"\1***@\2", s))


def redact(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: redact(v) for k, v in obj.items() if str(k).lower() not in _SECRET_KEYS}
    if isinstance(obj, list | tuple):
        return [redact(v) for v in obj]
    if isinstance(obj, str):
        return _text(obj)
    return obj
