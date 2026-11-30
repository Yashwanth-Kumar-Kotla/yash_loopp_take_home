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


from core.orchestrator.speech import speakable, written_emails  # noqa: E402


@pytest.mark.parametrize(
    ("heard", "shown"),
    [
        (
            "So it's pro dot Priya at example dot com, and my PIN is 2222.",
            "So it's pro.priya@example.com, and my PIN is 2222.",
        ),
        ("ent dot eli at example dot com", "ent.eli@example.com"),
        ("My email is pro.priya at example.com", "My email is pro.priya@example.com"),
        ("pro dot expired dot omar at example dot com PIN 4444", "pro.expired.omar@example.com PIN 4444"),
        ("my email is sam at gmail dot com", "my email is sam@gmail.com"),
        ("I'm at home right now", "I'm at home right now"),  # no domain: not an email
        ("look at the order", "look at the order"),
        ("pro.priya@example.com", "pro.priya@example.com"),  # already written
        ("My email is pro dot pia.", "My email is pro dot pia."),  # incomplete: left alone
    ],
)
def test_written_emails(heard: str, shown: str) -> None:
    assert written_emails(heard) == shown


@pytest.mark.parametrize(
    ("text", "said"),
    [
        (
            "I heard pro.priya@example.com. Is that right?",
            "I heard pro dot priya at example dot com. Is that right?",
        ),
        ("The refund reference is RF-9cc58722.", "The refund reference is R F ending in 8 7 2 2."),
        ("Ticket T-1042 is open.", "Ticket T-1042 is open."),
        ("Your order ORD-1182 is eligible.", "Your order O R D eleven eighty-two is eligible."),
        ("Nothing to change here.", "Nothing to change here."),
    ],
)
def test_speakable(text: str, said: str) -> None:
    assert speakable(text) == said


from core.orchestrator.speech import dictation_unfinished  # noqa: E402


@pytest.mark.parametrize(
    ("text", "unfinished"),
    [
        ("My email is pro dot pia.", True),  # live call: cut off mid-address
        ("my email is pro.priya", True),
        ("So it's pro.priya@example.com, and my PIN is", True),
        ("my PIN is 2 2", True),
        ("pro.priya@example.com and my PIN is 2222. Please refund my order.", False),
        ("How do I reset my password?", False),
        ("My email is pro.priya@example.com", False),  # a complete address on its own is a full turn
        ("Yes.", False),
        ("I don't remember my PIN", False),
        ("my files on dropbox dot com won't sync", False),  # not dictation: doesn't end on the address
        ("My email is pro dot priya, can you check my plan?", False),
        ("pro dot priya", False),  # bare fragment: only waits if the agent just asked for the email
    ],
)
def test_dictation_unfinished(text: str, unfinished: bool) -> None:
    assert dictation_unfinished(text) is unfinished


def test_bare_fragment_waits_right_after_the_agent_asked_for_the_email() -> None:
    assert dictation_unfinished("pro dot priya", asked_for_email=True)
