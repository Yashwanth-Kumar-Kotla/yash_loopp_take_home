from pathlib import Path

from core.config.rules import TierRule, load_rules

RULES = Path(__file__).resolve().parents[2] / "data" / "policy_rules.yaml"


def test_pro_rule() -> None:
    assert load_rules(RULES).for_tier("pro") == TierRule(cap_cents=10000, window_days=30, max_per_30d=1)


def test_free_cap_zero() -> None:
    assert load_rules(RULES).for_tier("free").cap_cents == 0


def test_enterprise_rule() -> None:
    assert load_rules(RULES).for_tier("enterprise") == TierRule(
        cap_cents=50000, window_days=60, max_per_30d=3
    )


def test_active_contract_required() -> None:
    assert load_rules(RULES).required_contract_status == "active"
