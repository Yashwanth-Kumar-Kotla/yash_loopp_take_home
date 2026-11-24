from pathlib import Path

import pytest

from core.chaos import ChaosFlags
from core.pricing import Usage, cost_usd, load_pricing

PRICING = Path(__file__).resolve().parents[2] / "pricing.yaml"


def test_cost_gpt_mini() -> None:
    p = load_pricing(PRICING)
    usage = Usage(model="gpt-4.1-mini", input_tokens=1_000_000, output_tokens=0)
    assert cost_usd(usage, p) == pytest.approx(p.models["gpt-4.1-mini"].input_per_1m)


def test_cost_includes_cached_discount() -> None:
    p = load_pricing(PRICING)
    m = p.models["gpt-4.1-mini"]
    # 1M input tokens of which 400k were cached: cached ones bill at the cached rate.
    usage = Usage(model="gpt-4.1-mini", input_tokens=1_000_000, output_tokens=0, cached_tokens=400_000)
    expected = 0.6 * m.input_per_1m + 0.4 * m.cached_input_per_1m
    assert cost_usd(usage, p) == pytest.approx(expected)
    assert cost_usd(usage, p) < m.input_per_1m


def test_cost_voice_and_embeddings() -> None:
    p = load_pricing(PRICING)
    usage = Usage(
        model="gpt-4.1-mini",
        input_tokens=0,
        output_tokens=0,
        stt_seconds=60,
        tts_chars=1000,
        embed_tokens=1_000_000,
    )
    assert cost_usd(usage, p) == pytest.approx(p.stt_per_minute + p.tts_per_1k_chars + p.embed_per_1m)


def test_unknown_model_costs_zero_not_crash() -> None:
    p = load_pricing(PRICING)
    assert cost_usd(Usage(model="mystery", input_tokens=10, output_tokens=10), p) == 0.0


def test_chaos_consume_once() -> None:
    c = ChaosFlags(fail_next_tool=True)
    assert c.consume("fail_next_tool") is True
    assert c.consume("fail_next_tool") is False
    assert c.fail_next_tool is False
