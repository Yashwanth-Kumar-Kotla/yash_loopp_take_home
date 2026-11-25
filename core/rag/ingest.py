"""Ingest policy markdown → chunks → pgvector.  Usage: python -m core.rag.ingest

Idempotent via a content fingerprint (fix #6): sha256(file text + CHUNKER_VERSION + embed model).
Unchanged → skipped, no embedding calls. Edited text, new chunking logic or a new embedding model →
that document's chunks are replaced. The "version" frontmatter is informational only.
"""

import asyncio
import hashlib
from pathlib import Path

import asyncpg
from openai import AsyncOpenAI

from core.config.settings import get_settings
from core.db.pool import create_pool
from core.rag.chunker import chunk_markdown, parse_doc
from core.rag.embeddings import Embedder, OpenAIEmbedder
from core.rag.retriever import vector_literal

POLICIES = Path(__file__).resolve().parents[2] / "data" / "policies"
CHUNKER_VERSION = "2"  # bump when chunker.py output changes (v2: stable heading-path chunk ids)


def fingerprint(raw: str, embed_model: str) -> str:
    return hashlib.sha256(f"{CHUNKER_VERSION}\0{embed_model}\0{raw}".encode()).hexdigest()


async def ingest(
    pool: asyncpg.Pool,
    embedder: Embedder,
    folder: Path = POLICIES,
    embed_model: str = "text-embedding-3-small",
) -> int:
    total = 0
    for path in sorted(folder.glob("*.md")):  # noqa: ASYNC240 - offline batch job, 10 small files
        doc = parse_doc(path)
        digest = fingerprint(path.read_text(), embed_model)
        async with pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow("SELECT id, content_hash FROM documents WHERE slug = $1", doc.slug)
            if row and row["content_hash"] == digest:
                n = await conn.fetchval("SELECT count(*) FROM chunks WHERE document_id = $1", row["id"])
                if n:
                    total += n
                    continue
            chunks = chunk_markdown(doc)
            vectors = await embedder.embed([c.embed_text for c in chunks])
            doc_id = await conn.fetchval(
                """INSERT INTO documents (slug, title, doc_type, applies_to_tiers, version, effective_date,
                                          content_hash)
                   VALUES ($1, $2, $3, $4, $5, $6::text::date, $7)
                   ON CONFLICT (slug) DO UPDATE SET title = EXCLUDED.title, doc_type = EXCLUDED.doc_type,
                     applies_to_tiers = EXCLUDED.applies_to_tiers, version = EXCLUDED.version,
                     effective_date = EXCLUDED.effective_date, content_hash = EXCLUDED.content_hash
                   RETURNING id""",
                doc.slug,
                doc.title,
                doc.doc_type,
                list(doc.applies_to_tiers),
                doc.version,
                doc.effective_date,
                digest,
            )
            await conn.execute("DELETE FROM chunks WHERE document_id = $1", doc_id)
            await conn.executemany(
                """INSERT INTO chunks (id, document_id, ordinal, heading_path, content, token_count,
                                       applies_to_tiers, embedding)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8::vector)""",
                [
                    (
                        c.id,
                        doc_id,
                        c.ordinal,
                        c.heading_path,
                        c.content,
                        c.token_count,
                        list(c.applies_to_tiers),
                        vector_literal(v),
                    )
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )
            total += len(chunks)
    return total


async def _main() -> None:
    s = get_settings()
    pool = await create_pool(s.database_url)
    n = await ingest(
        pool, OpenAIEmbedder(AsyncOpenAI(api_key=s.openai_api_key), s.embed_model), embed_model=s.embed_model
    )
    await pool.close()
    print(f"ingest: {n} chunks")


if __name__ == "__main__":
    asyncio.run(_main())
