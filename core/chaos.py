from typing import Literal

from pydantic import BaseModel, PrivateAttr

ChaosFlag = Literal["fail_next_tool", "llm_timeout_next", "rate_limit_next"]


class ChaosFlags(BaseModel):
    """Demo-only failure switches. Stored in sessions.state["chaos"] so api and voice-agent share them."""

    fail_next_tool: bool = False
    llm_timeout_next: bool = False
    rate_limit_next: bool = False
    _consumed: set[str] = PrivateAttr(default_factory=set)

    def consume(self, flag: ChaosFlag) -> bool:
        """Return True exactly once if the flag is set, then reset it."""
        if getattr(self, flag):
            setattr(self, flag, False)
            self._consumed.add(flag)
            return True
        return False

    @property
    def consumed(self) -> set[str]:
        return set(self._consumed)
