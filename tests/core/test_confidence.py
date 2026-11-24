from core.rag.confidence import band, confidence, cosine_norm
from core.rag.retriever import rrf


def test_rrf_order() -> None:
    fused = rrf([["a", "b"], ["b", "c"]])
    assert fused[0][0] == "b"
    assert {k for k, _ in fused} == {"a", "b", "c"}


def test_rrf_score_formula() -> None:
    fused = dict(rrf([["a"]], k=60))
    assert fused["a"] == 1 / 61


def test_confidence_bounds() -> None:
    for cos in ([], [1.0], [0.0, 0.0, 0.0], [0.99, 0.1, 0.05], [0.5]):
        for lex in (True, False):
            assert 0.0 <= confidence(cos, lex) <= 1.0


def test_confidence_high() -> None:
    assert confidence([0.78, 0.60, 0.55], True) >= 0.70


def test_confidence_low() -> None:
    assert confidence([0.30, 0.29, 0.28], False) < 0.45


def test_confidence_empty_is_zero() -> None:
    assert confidence([], False) == 0.0


def test_cosine_norm_clips() -> None:
    assert cosine_norm(0.1) == 0.0
    assert cosine_norm(0.9) == 1.0
    assert cosine_norm(0.5) == 0.5


def test_band_edges() -> None:
    assert band(0.45, 0.45, 0.70) == "verify"
    assert band(0.70, 0.45, 0.70) == "answer"
    assert band(0.4499, 0.45, 0.70) == "escalate"
