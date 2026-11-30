"""Train the fast intent classifier on data/intent/labeled.jsonl; report held-out accuracy by confidence.

Intent label: the category the message was written for (G1 itself calls a bare "two two two two" out of scope
when it has no conversation context). Flags (needs_account, needs_kb): G1's.

    uv run python scripts/train_intent.py   → data/intent/model.npz
"""

import json
import random
from pathlib import Path

from core.orchestrator.fast_intent import MODEL_PATH, train
from core.orchestrator.speech import written_emails

DATA = Path(__file__).resolve().parents[1] / "data" / "intent" / "labeled.jsonl"
CATEGORY_INTENT = {
    "policy": "in_scope",
    "howto": "in_scope",
    "account_status": "in_scope",
    "account_action": "in_scope",
    "credentials_only": "in_scope",
    "out_of_scope": "out_of_scope",
    "identity": "assistant_identity",
    "audio": "audio_issue",
    "chitchat": "chitchat",
    "abusive": "abusive",
    "human": "human_request",
}


def rows() -> list[list[tuple[str, str, bool, bool]]]:
    """One group per labeled message: the text as written and, for voice, with emails written out. Groups are
    split whole, so a near-duplicate never sits on both sides of the held-out split."""
    out = []
    for line in DATA.read_text().splitlines():
        r = json.loads(line)
        intent = CATEGORY_INTENT[r["category"]]
        account = bool(r["needs_account"]) and intent == "in_scope"
        kb = bool(r["needs_kb"]) and intent == "in_scope"
        if r["category"] == "credentials_only":
            account = kb = False
        out.append([(t, intent, account, kb) for t in {r["text"], written_emails(r["text"])}])
    return out


def fit(data: list[tuple[str, str, bool, bool]]):  # type: ignore[no-untyped-def]
    texts, intents, acc, kb = (list(c) for c in zip(*data, strict=True))
    return train(texts, intents, acc, kb)  # type: ignore[arg-type]


def main() -> None:
    groups = rows()
    random.Random(7).shuffle(groups)
    cut = int(len(groups) * 0.8)
    data = [r for g in groups for r in g]
    model = fit([r for g in groups[:cut] for r in g])
    held = [g[0] for g in groups[cut:]]
    print(f"train {cut} messages · held out {len(held)}")
    preds = [(model.predict(t), i, a, k) for t, i, a, k in held]
    for thr in (0.0, 0.6, 0.7, 0.8, 0.9):
        sure = [(p, i, a, k) for p, i, a, k in preds if p.confidence >= thr]
        if not sure:
            continue
        ok = sum(p.result.intent == i for p, i, _, _ in sure)
        share, acc = len(sure) / len(preds), ok / len(sure)
        print(f"confidence ≥ {thr:.1f}: decides {share:5.0%} of turns, intent accuracy {acc:6.1%}")
    ins = [(p, a, k) for p, i, a, k in preds if i == "in_scope" and p.result.intent == "in_scope"]
    kb_pos = [(p, k) for p, _, k in ins if k]
    acc_pos = [(p, a) for p, a, _ in ins if a]
    kb_recall = sum(p.result.needs_kb for p, _ in kb_pos) / max(1, len(kb_pos))
    acc_recall = sum(p.result.needs_account for p, _ in acc_pos) / max(1, len(acc_pos))
    print(f"needs_kb recall {kb_recall:.1%} (missed search = risk)")
    print(f"needs_account recall {acc_recall:.1%}")
    wrong_decline = [
        t
        for (t, i, _, _), (p, *_) in zip(held, preds, strict=True)
        if i == "in_scope" and p.result.intent != "in_scope"
    ]
    print(f"in-scope messages it would NOT treat as in scope: {len(wrong_decline)}", wrong_decline[:5])
    fit(data).save(MODEL_PATH)  # final model on everything
    print(f"saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
