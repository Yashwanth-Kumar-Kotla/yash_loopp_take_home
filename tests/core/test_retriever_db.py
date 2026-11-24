"""Retrieval against the real corpus. Uses a deterministic fake embedder so tests need no API key:
it embeds by hashing words into buckets, so lexical overlap ≈ cosine similarity."""

import hashlib
import math
from pathlib import Path

import asyncpg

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
