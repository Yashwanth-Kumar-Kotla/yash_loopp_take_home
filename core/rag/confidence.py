"""Retrieval confidence (spec §6.4 G2).

conf = 0.7·cosine_norm(top1) + 0.3·margin_norm + 0.05·lexical_hit, clipped to [0, 1]
  cosine_norm(c) = clip((c − 0.20) / 0.60, 0, 1)
  margin_norm    = clip((top1 − top3) / 0.15, 0, 1)   (top3 = 0 when fewer than 3 results)
A high, clearly separated top hit is confident. A flat list of mediocre hits is not.
"""

from typing import Literal

Band = Literal["answer", "verify", "escalate"]


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


def cosine_norm(c: float) -> float:
    return _clip((c - 0.20) / 0.60)


def confidence(cosines_sorted_desc: list[float], lexical_hit: bool) -> float:
    if not cosines_sorted_desc:
        return 0.0
    top1 = cosines_sorted_desc[0]
    top3 = cosines_sorted_desc[2] if len(cosines_sorted_desc) >= 3 else 0.0
    margin_norm = _clip((top1 - top3) / 0.15)
    return _clip(0.7 * cosine_norm(top1) + 0.3 * margin_norm + (0.05 if lexical_hit else 0.0))


def band(conf: float, tau_lo: float, tau_hi: float) -> Band:
    if conf >= tau_hi:
        return "answer"
    if conf >= tau_lo:
        return "verify"
    return "escalate"
