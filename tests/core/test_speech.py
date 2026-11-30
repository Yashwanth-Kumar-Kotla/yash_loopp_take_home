import pytest

from core.orchestrator.speech import spoken_dollars, spoken_order_id


@pytest.mark.parametrize(
    ("cents", "said"),
    [
        (7900, "seventy-nine dollars"),
        (100, "one dollar"),
        (50000, "five hundred dollars"),
        (4900, "forty-nine dollars"),
        (7950, "seventy-nine dollars and fifty cents"),
        (101, "one dollar and one cent"),
        (123456, "one thousand two hundred thirty-four dollars and fifty-six cents"),
        (0, "zero dollars"),
    ],
)
def test_spoken_dollars(cents: int, said: str) -> None:
    assert spoken_dollars(cents) == said


@pytest.mark.parametrize(
    ("order_id", "said"),
    [
        ("ORD-1182", "O R D eleven eighty-two"),
        ("ORD-2150", "O R D twenty-one fifty"),
        ("ORD-1101", "O R D eleven oh one"),
        ("ORD-1100", "O R D eleven hundred"),
        ("ord-4401", "O R D forty-four oh one"),
        ("ORD-55", "O R D five five"),
    ],
)
def test_spoken_order_id(order_id: str, said: str) -> None:
    assert spoken_order_id(order_id) == said
