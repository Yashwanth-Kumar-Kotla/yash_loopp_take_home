"""Per-plan refund rules (cap, window, frequency) loaded from data/policy_rules.yaml. The policy gate
enforces these in code; the policy documents explain them to the customer."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

Tier = Literal["free", "pro", "enterprise"]
TIERS: tuple[Tier, ...] = ("free", "pro", "enterprise")


class TierRule(BaseModel, frozen=True):
    cap_cents: int
    window_days: int | None
    max_per_30d: int


class PolicyRules(BaseModel, frozen=True):
    required_contract_status: str
    tiers: dict[Tier, TierRule]

    def for_tier(self, tier: Tier) -> TierRule:
        return self.tiers[tier]


def load_rules(path: Path | str) -> PolicyRules:
    with open(path) as f:
        return PolicyRules.model_validate(yaml.safe_load(f))
