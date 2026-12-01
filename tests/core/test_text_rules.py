import pytest

from core.orchestrator.rules import plain_yes_no


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("yes", "affirm"),
        ("Yes please.", "affirm"),
        ("yeah, go ahead", "affirm"),
        ("ok do it", "affirm"),
        ("Go ahead.", "affirm"),
        ("Yes, that's right", "affirm"),
        ("Sounds good, thanks!", None),  # no clear yes word: the classifier decides
        ("no", "deny"),
        ("No thanks.", "deny"),
        ("cancel", "deny"),
        ("nope, don’t", "deny"),  # curly apostrophe from voice transcripts
        ("no, go ahead", None),  # mixed
        ("don't do it", None),  # mixed by phrase: the classifier decides
        ("ok, not now", None),
        ("yes but only $50", None),
        ("yes, and what's my plan?", None),
        ("no wait, refund ORD-1101", None),
        ("yes yes yes yes yes yes yes", None),  # too long to be a plain answer
        ("", None),
    ],
)
def test_plain_yes_no(text: str, expected: str | None) -> None:
    assert plain_yes_no(text) == expected


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Bye, thank you.", "bye"),
        ("Thank you so much, bye!", "bye"),
        ("ok thanks, have a good day", "bye"),
        ("Goodbye", "bye"),
        ("Thanks!", "thanks"),
        ("thank you so much", "thanks"),
        ("Great, I appreciate it.", "thanks"),
        ("Thanks, can you also check my plan?", None),  # a real request: normal turn
        ("thanks but the refund didn't go through", None),
        ("bye bye bye bye bye bye bye bye bye", None),  # too long to be a plain closing
        ("Yes.", None),
        ("Hi, how are you?", "hello"),
        ("Good. How are you?", "hello"),
        ("hello there", "hello"),
        ("Hey, good morning!", "hello"),
        ("hi, how do I reset my password?", None),  # a real question: normal turn
        ("I said goodbye.", "bye"),  # live call: stayed open after this
        ("Okay then, bye.", "bye"),
        ("Why did you say bye?", None),  # a question, not a goodbye
        ("How are you able to help me with refunds?", None),
    ],
)
def test_closing(text: str, kind: str | None) -> None:
    from core.orchestrator.rules import small_talk

    assert small_talk(text) == kind


@pytest.mark.parametrize(
    ("text", "status", "refund"),
    [
        ("Did you refund my order?", True, False),
        ("Is it active? You just refunded it, right?", True, False),
        ("Please refund my most recent order.", False, True),
        ("refund $900 on ORD-2150", False, True),
        ("How do refunds work on Pro?", False, False),
    ],
)
def test_status_question_and_refund_request(text: str, status: bool, refund: bool) -> None:
    from core.orchestrator.rules import refund_request, status_question

    assert status_question(text) is status
    assert refund_request(text) is refund


def test_search_query_uses_the_policy_topic_for_refund_requests_and_drops_credentials() -> None:
    from core.orchestrator.rules import search_query

    refund = search_query("I'm a@b.com, PIN 2222. Refund my last order", "pro")
    assert refund.startswith("refund policy for the pro plan")
    assert search_query("I'm a@b.com, PIN 2222. How do I set up SSO?", None) == "I'm , . How do I set up SSO?"


def test_asked_cents() -> None:
    from core.orchestrator.rules import asked_cents

    assert asked_cents("refund $900 on ORD-2150, or $1,250.50 total") == 125050
    assert asked_cents("refund my order") is None
