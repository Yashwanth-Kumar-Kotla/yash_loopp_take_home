from decimal import Decimal

import pytest

from core.tools.gate import to_cents


@pytest.mark.parametrize("value", [79, 79.0, "$79", "78.999", "79", Decimal("79.00"), " $79.00 "])
def test_to_cents_formats(value: object) -> None:
    assert to_cents(value) == 7900  # type: ignore[arg-type]


def test_to_cents_thousands_separator() -> None:
    assert to_cents("1,000.50") == 100050


def test_to_cents_half_up() -> None:
    assert to_cents("0.005") == 1
    assert to_cents("100.004") == 10000


@pytest.mark.parametrize("bad", ["", "abc", "-5", "1e999999", "NaN"])
def test_to_cents_rejects_garbage(bad: str) -> None:
    with pytest.raises(ValueError):
        to_cents(bad)
