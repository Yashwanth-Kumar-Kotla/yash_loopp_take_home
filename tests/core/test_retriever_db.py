"""Retrieval against the real corpus. Uses a deterministic fake embedder so tests need no API key:
it embeds by hashing words into buckets, so lexical overlap ≈ cosine similarity."""

import hashlib
import math
from pathlib import Path

import asyncpg
import pytest

from core.rag.ingest import ingest
from core.rag.retriever import Retriever

POLICIES = Path(__file__).resolve().parents[2] / "data" / "policies"


class HashEmbedder:
    dim = 1536

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in t.lower().split():
                w = w.strip(".,:;()|?!\"'")
                if len(w) > 2:
                    v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


async def test_ingest_idempotent(pool: asyncpg.Pool) -> None:
    emb = HashEmbedder()
    n1 = await ingest(pool, emb, POLICIES)
    n2 = await ingest(pool, emb, POLICIES)
    assert n1 == n2 > 0
    assert await pool.fetchval("SELECT count(*) FROM chunks") == n1


async def test_tier_filter(pool: asyncpg.Pool) -> None:
    emb = HashEmbedder()
    await ingest(pool, emb, POLICIES)
    r = Retriever(pool, emb, tau_lo=0.45, tau_hi=0.70)
    res = await r.search("Enterprise uptime SLA service credit", tier="pro")
    assert res.chunks
    assert all("Enterprise uptime SLA" not in c.heading_path for c in res.chunks)
    res_ent = await r.search("Enterprise uptime SLA service credit", tier="enterprise")
    assert any("Enterprise uptime SLA" in c.heading_path for c in res_ent.chunks)


async def test_public_only_when_unverified(pool: asyncpg.Pool) -> None:
    emb = HashEmbedder()
    await ingest(pool, emb, POLICIES)
    r = Retriever(pool, emb, tau_lo=0.45, tau_hi=0.70)
    res = await r.search("cancel subscription", tier=None)
    # cancellation.md applies only to pro+enterprise, so it is not public
    assert all(not c.id.startswith("cancellation#") for c in res.chunks)


async def test_lexical_rescue(pool: asyncpg.Pool) -> None:
    emb = HashEmbedder()
    await ingest(pool, emb, POLICIES)
    r = Retriever(pool, emb, tau_lo=0.45, tau_hi=0.70)
    res = await r.search("SSO", tier="enterprise")
    assert any(c.id.startswith("account-security#") and "SSO" in c.heading_path for c in res.chunks)
    assert res.lexical_hit


async def test_result_shape(pool: asyncpg.Pool) -> None:
    emb = HashEmbedder()
    await ingest(pool, emb, POLICIES)
    r = Retriever(pool, emb, tau_lo=0.45, tau_hi=0.70)
    res = await r.search("refund limits pro plan", tier="pro", k=5)
    assert 1 <= len(res.chunks) <= 5
    assert res.band in ("answer", "verify", "escalate")
    assert res.chunks[0].rrf >= res.chunks[-1].rrf


class CountingEmbedder(HashEmbedder):
    def __init__(self) -> None:
        self.texts = 0

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.texts += len(texts)
        return await super().embed(texts)


DOC = """---
title: Test Policy
slug: test-policy
doc_type: policy
applies_to_tiers: [free, pro, enterprise]
effective_date: 2026-01-01
version: 1
---

## Rule

{body}
"""


async def test_ingest_reembeds_when_content_changes_without_version_bump(
    pool: asyncpg.Pool, tmp_path: Path
) -> None:
    """Fix #6: an edited document (same version number) must be re-chunked and re-embedded."""
    (tmp_path / "test-policy.md").write_text(DOC.format(body="Refunds take 5 days."))
    emb = CountingEmbedder()
    await ingest(pool, emb, tmp_path)
    first = emb.texts
    await ingest(pool, emb, tmp_path)
    assert emb.texts == first  # unchanged → no embedding calls

    (tmp_path / "test-policy.md").write_text(DOC.format(body="Refunds take 10 days."))
    await ingest(pool, emb, tmp_path)
    assert emb.texts > first
    content = await pool.fetchval("SELECT content FROM chunks WHERE id = 'test-policy#rule'")
    assert "10 days" in content


async def test_ingest_reembeds_when_chunker_version_changes(
    pool: asyncpg.Pool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core.rag import ingest as ingest_mod

    (tmp_path / "test-policy.md").write_text(DOC.format(body="Refunds take 5 days."))
    emb = CountingEmbedder()
    await ingest(pool, emb, tmp_path)
    first = emb.texts
    monkeypatch.setattr(ingest_mod, "CHUNKER_VERSION", "test-bump")
    await ingest(pool, emb, tmp_path)
    assert emb.texts > first


async def test_search_works_without_vector_codec(pool: asyncpg.Pool) -> None:
    """Live bug: a pool whose connections never registered the pgvector codec (server started before the
    extension existed, or the DB was reset under it) failed every search. Retrieval must not depend on it."""
    from tests.conftest import TEST_DB

    emb = HashEmbedder()
    await ingest(pool, emb, POLICIES)
    raw = await asyncpg.create_pool(TEST_DB, min_size=1, max_size=2)  # no init → no vector codec
    try:
        res = await Retriever(raw, emb, tau_lo=0.40, tau_hi=0.70).search("refund limits pro plan", tier="pro")
        assert res.chunks
    finally:
        await raw.close()


async def test_ingest_works_without_vector_codec(tmp_path: Path) -> None:
    from core.db.migrate import migrate
    from tests.conftest import TEST_DB

    raw = await asyncpg.create_pool(TEST_DB, min_size=1, max_size=2)
    try:
        await migrate(raw, seed=True, reset=True)
        (tmp_path / "test-policy.md").write_text(DOC.format(body="Refunds take 5 days."))
        assert await ingest(raw, HashEmbedder(), tmp_path) == 1
    finally:
        await raw.close()
