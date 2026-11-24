import re
from pathlib import Path

from core.config.rules import load_rules
from core.rag.chunker import parse_doc

ROOT = Path(__file__).resolve().parents[2]
POLICIES = ROOT / "data" / "policies"


def test_ten_policy_docs_parse() -> None:
    docs = [parse_doc(p) for p in sorted(POLICIES.glob("*.md"))]
    assert len(docs) == 10
    assert len({d.slug for d in docs}) == 10
    for d in docs:
        assert d.title and d.body.strip()
        assert set(d.applies_to_tiers) <= {"free", "pro", "enterprise"}


def test_refund_md_matches_rules() -> None:
    rules = load_rules(ROOT / "data" / "policy_rules.yaml")
    text = (POLICIES / "refunds.md").read_text()
    # The tier table row: | Pro | $100 | 30 days | 1 |
    for tier, label in (("pro", "Pro"), ("enterprise", "Enterprise")):
        r = rules.for_tier(tier)
        m = re.search(rf"^\|\s*{label}\s*\|\s*\$([\d,]+)\s*\|\s*(\d+) days\s*\|\s*(\d+)\s*\|", text, re.M)
        assert m, f"missing {label} row in refunds.md table"
        assert int(m.group(1).replace(",", "")) * 100 == r.cap_cents
        assert int(m.group(2)) == r.window_days
        assert int(m.group(3)) == r.max_per_30d
    assert re.search(r"^\|\s*Free\s*\|\s*\$0\s*\|", text, re.M)
