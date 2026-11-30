import pytest

from core.orchestrator.guards import plain_yes_no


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
        ("How are you able to help me with refunds?", None),
    ],
)
def test_closing(text: str, kind: str | None) -> None:
    from core.orchestrator.guards import closing

    assert closing(text) == kind
