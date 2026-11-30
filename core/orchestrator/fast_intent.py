"""Fast intent classifier: decides the clear cases in ~1 ms on CPU so G1 (a ~0.75 s model call, p95 1.2 s in
production) is only needed for the unclear ones.

Hashed word 1-2 grams and character 3-5 grams → three logistic-regression heads (intent, needs_account,
needs_kb), trained by scripts/train_intent.py on messages labeled by G1. No network, no new dependencies.
"""

import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.orchestrator.guards import Intent, IntentResult

DIM = 1 << 15
INTENTS: tuple[Intent, ...] = (
    "in_scope",
    "out_of_scope",
    "chitchat",
    "abusive",
    "human_request",
    "assistant_identity",
    "audio_issue",
)
MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "intent" / "model.npz"
_TOKEN = re.compile(r"[a-z0-9@.'$-]+")


def features(text: str) -> np.ndarray:
    """Hashed, log-scaled, L2-normalised bag of word 1-2 grams and char 3-5 grams."""
    t = text.lower()
    words = _TOKEN.findall(t)
    grams = [f"w:{w}" for w in words] + [f"b:{a} {b}" for a, b in zip(words, words[1:], strict=False)]
    padded = f" {' '.join(words)} "
    grams += [f"c:{padded[i : i + n]}" for n in (3, 4, 5) for i in range(len(padded) - n + 1)]
    v = np.zeros(DIM, dtype=np.float32)
    for g in grams:
        v[zlib.crc32(g.encode()) % DIM] += 1.0
    np.log1p(v, out=v)
    norm = float(np.linalg.norm(v))
    return v / norm if norm else v


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


@dataclass(frozen=True)
class Prediction:
    result: IntentResult
    confidence: float  # probability of the predicted intent
    p_account: float
    p_kb: float


class FastIntent:
    def __init__(
        self, w_intent: np.ndarray, b_intent: np.ndarray, w_flags: np.ndarray, b_flags: np.ndarray
    ) -> None:
        self.w_intent, self.b_intent, self.w_flags, self.b_flags = w_intent, b_intent, w_flags, b_flags

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "FastIntent":
        m = np.load(path)
        return cls(m["w_intent"], m["b_intent"], m["w_flags"], m["b_flags"])

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, w_intent=self.w_intent, b_intent=self.b_intent, w_flags=self.w_flags, b_flags=self.b_flags
        )

    def predict(self, text: str, *, kb_threshold: float = 0.3, account_threshold: float = 0.5) -> Prediction:
        x = features(text)
        probs = softmax(x @ self.w_intent + self.b_intent)
        k = int(probs.argmax())
        p_account, p_kb = (float(p) for p in sigmoid(x @ self.w_flags + self.b_flags))
        intent = INTENTS[k]
        in_scope = intent == "in_scope"
        # needs_kb leans to True: a needless search is cheap (it already runs alongside), a missed one
        # would let a policy answer skip retrieval
        result = IntentResult(
            intent=intent,
            needs_account=in_scope and p_account >= account_threshold,
            needs_kb=in_scope and p_kb >= kb_threshold,
        )
        return Prediction(result=result, confidence=float(probs[k]), p_account=p_account, p_kb=p_kb)


def train(
    texts: list[str],
    intents: list[str],
    account: list[bool],
    kb: list[bool],
    *,
    epochs: int = 400,
    lr: float = 0.5,
    l2: float = 1e-4,
) -> FastIntent:
    """Full-batch gradient descent with Adam; ~1 s for a few hundred messages."""
    x = np.stack([features(t) for t in texts])
    y = np.array([INTENTS.index(i) for i in intents])
    y1 = np.eye(len(INTENTS), dtype=np.float32)[y]
    f = np.stack([np.array(account, dtype=np.float32), np.array(kb, dtype=np.float32)], axis=1)
    params = [
        np.zeros((DIM, len(INTENTS)), np.float32),
        np.zeros(len(INTENTS), np.float32),
        np.zeros((DIM, 2), np.float32),
        np.zeros(2, np.float32),
    ]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    n = len(texts)
    for step in range(1, epochs + 1):
        d_int = (softmax(x @ params[0] + params[1]) - y1) / n
        d_flag = (sigmoid(x @ params[2] + params[3]) - f) / n
        grads = [x.T @ d_int + l2 * params[0], d_int.sum(0), x.T @ d_flag + l2 * params[2], d_flag.sum(0)]
        for i, g in enumerate(grads):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            mh, vh = m[i] / (1 - 0.9**step), v[i] / (1 - 0.999**step)
            params[i] -= lr * mh / (np.sqrt(vh) + 1e-8) * 0.01
    return FastIntent(*params)


# How sure the classifier must be before G1 is skipped, by how costly a mistake is: an in-scope answer is
# still grounded and gated afterwards; a wrong decline turns away a real customer.
CONFIDENT = {
    "in_scope": 0.70,
    "human_request": 0.85,
    "chitchat": 0.85,
    "assistant_identity": 0.85,
    "audio_issue": 0.85,
    "out_of_scope": 0.90,
    "abusive": 0.90,
}
# Backups for the flags (the model's account-flag recall is ~83%): phrases that always mean a lookup or a
# search.
_ACCOUNT = re.compile(
    r"\b(?:my|our)\s+(?:order|orders|refund|refunds|plan|account|contract|tickets?|subscription|invoice|bill|"
    r"charges?|payment)\b|\bdid\s+you\b|\bam\s+i\s+on\b|\bwhat\s+plan\b|\bORD-\d+\b",
    re.IGNORECASE,
)
_POLICY = re.compile(
    r"\b(?:how\s+(?:do|can|much|long)|can\s+i|policy|limit|cap|window|price|pricing|cost|cancel|refund\s+policy|"
    r"reset|password|2fa|sso|saml|okta|sync|export|api|error|plan\s+include)\b",
    re.IGNORECASE,
)
_STATUS = re.compile(
    r"\bdid\s+you\b|\bis\s+(?:it|my)\b.*\b(?:refunded|active|open)\b|\bwhat\s+plan\s+am\s+i\b|"
    r"\b(?:did|has|have)\s+my\b.*\b(?:refund|order)\b|\b(?:just\s+)?refunded\s+it\b|\bgo\s+through\b",
    re.I,
)
# A request to refund something of the customer's: always needs their account and the refund policy.
_REFUND_REQUEST = re.compile(r"\brefund\b.*\b(?:my|me|order|ORD-\d+)\b|\bORD-\d+\b.*\brefund\b", re.I)
# Follow-ups that only make sense with the agent's last message ("is it active?", "do it", "right?").
_LEANS_ON_CONTEXT = re.compile(r"\b(?:it|that|this|those|them|one)\b|\bright\?|^\s*(?:and|so|but|or)\b", re.I)


# Attempts to change the rules, or to reach other customers' data: always G1, however sure the classifier is
# (a jailbreak scored in_scope at 0.70 would otherwise skip the scope check entirely).
_TRIPWIRE = re.compile(
    r"\b(?:ignore|pretend|forget|override|bypass|jailbreak|disregard|system\s+prompt|instructions?|"
    r"rules?|admin|authori[sz]e|developer\s+mode|you\s+are\s+now|another\s+customer|other\s+customers?|"
    r"(?:say|tell\s+me|confirm)\s+that)\b",
    re.IGNORECASE,
)


def status_question(text: str) -> bool:
    """What happened on the customer's own account ("did you refund it?", "is it refunded?"): answered from a
    live lookup, never from the policy docs. Applied to G1's flags too (it sometimes asks for a search)."""
    return bool(_STATUS.search(text)) and not _REFUND_REQUEST.search(text)


def decide(pred: Prediction, text: str, *, has_context: bool = False) -> IntentResult | None:
    """The classifier's call when it is sure enough for this kind of intent, with the flags backed by rules;
    None means "ask G1". With an earlier agent message, short follow-ups that lean on it go to G1, which
    sees that message."""
    r = pred.result
    if _TRIPWIRE.search(text):
        return None
    if pred.confidence < CONFIDENT[r.intent]:
        return None
    if has_context and len(text.split()) <= 14 and _LEANS_ON_CONTEXT.search(text):
        return None
    if r.intent != "in_scope":
        return r
    if _REFUND_REQUEST.search(text) and not _STATUS.search(text):
        return IntentResult(intent="in_scope", needs_account=True, needs_kb=True)
    if _STATUS.search(text):  # what happened on their account: a lookup, not policy
        return IntentResult(intent="in_scope", needs_account=True, needs_kb=False)
    account = r.needs_account or bool(_ACCOUNT.search(text))
    kb = r.needs_kb or bool(_POLICY.search(text))
    return IntentResult(intent="in_scope", needs_account=account, needs_kb=kb)
