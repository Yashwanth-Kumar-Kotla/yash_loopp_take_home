"""Hybrid retrieval (spec §6.3): pgvector cosine top-20 + Postgres full-text top-20, both tier-filtered,
fused with Reciprocal Rank Fusion (k=60), top-5 returned with a G2 confidence score and band."""

import re

import asyncpg
from pydantic import BaseModel

from core.config.rules import Tier
from core.rag.confidence import Band, band, confidence
from core.rag.embeddings import Embedder

_WORD = re.compile(r"[A-Za-z0-9]+")
CANDIDATES = 20

# One round trip: both candidate lists plus content, tier filter in SQL.
# $3 NULL = unverified caller → only chunks that apply to every tier (public docs).
_SQL = f"""
WITH filt AS (
  SELECT id, heading_path, content, embedding, tsv FROM chunks
  WHERE CASE WHEN $3::text IS NULL
             THEN applies_to_tiers @> ARRAY['free','pro','enterprise']::text[]
             ELSE $3::text = ANY(applies_to_tiers) END
),
vec AS (
  SELECT id, 1 - (embedding <=> $1::vector) AS cos,
         row_number() OVER (ORDER BY embedding <=> $1::vector) AS rnk
  FROM filt ORDER BY embedding <=> $1::vector LIMIT {CANDIDATES}
),
fts AS (
  SELECT id, row_number() OVER (ORDER BY ts_rank_cd(tsv, q) DESC) AS rnk
  FROM filt, to_tsquery('english', $2) q
  WHERE $2 <> '' AND tsv @@ q
  ORDER BY ts_rank_cd(tsv, q) DESC LIMIT {CANDIDATES}
)
SELECT f.id, f.heading_path, f.content, 1 - (f.embedding <=> $1::vector) AS cos,
       v.rnk AS vec_rank, t.rnk AS fts_rank
FROM filt f LEFT JOIN vec v ON v.id = f.id LEFT JOIN fts t ON t.id = f.id
WHERE v.id IS NOT NULL OR t.id IS NOT NULL
"""


class ScoredChunk(BaseModel):
    id: str
    heading_path: str
    content: str
    cosine: float
    rrf: float


class RetrievalResult(BaseModel):
    chunks: list[ScoredChunk]
    confidence: float
    band: Band
    lexical_hit: bool


def vector_literal(v: list[float]) -> str:
    """pgvector text form '[0.1,0.2,…]', cast with ::vector in SQL. Works on ANY connection: no dependence
    on a per-connection codec (which silently breaks if the extension is created or recreated later)."""
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


def rrf(rank_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranks in rank_lists:
        for i, key in enumerate(ranks):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + i + 1)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def _or_query(text: str) -> str:
    """Natural-language question → OR tsquery, so any shared term counts (ranking does the rest)."""
    words = [w.lower() for w in _WORD.findall(text) if len(w) > 1]
    return " | ".join(dict.fromkeys(words))


class Retriever:
    def __init__(self, pool: asyncpg.Pool, embedder: Embedder, tau_lo: float, tau_hi: float) -> None:
        self._pool = pool
        self._embedder = embedder
        self.tau_lo = tau_lo
        self.tau_hi = tau_hi

    async def search(self, query: str, tier: Tier | None, k: int = 5) -> RetrievalResult:
        [vec] = await self._embedder.embed([query])
        rows = await self._pool.fetch(_SQL, vector_literal(vec), _or_query(query), tier)
        by_id = {r["id"]: r for r in rows}
        vec_list = [r["id"] for r in sorted((r for r in rows if r["vec_rank"]), key=lambda r: r["vec_rank"])]
        fts_list = [r["id"] for r in sorted((r for r in rows if r["fts_rank"]), key=lambda r: r["fts_rank"])]
        fused = rrf([vec_list, fts_list])[:k]
        chunks = [
            ScoredChunk(
                id=cid,
                heading_path=by_id[cid]["heading_path"],
                content=by_id[cid]["content"],
                cosine=float(by_id[cid]["cos"]),
                rrf=score,
            )
            for cid, score in fused
        ]
        top3_ids = {c.id for c in chunks[:3]}
        lexical_hit = bool(fts_list) and fts_list[0] in top3_ids
        cosines = sorted((float(by_id[i]["cos"]) for i in vec_list[:3]), reverse=True)
        conf = confidence(cosines, lexical_hit)
        return RetrievalResult(
            chunks=chunks, confidence=conf, band=band(conf, self.tau_lo, self.tau_hi), lexical_hit=lexical_hit
        )
