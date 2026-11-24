"""Ingest policy markdown → chunks → pgvector.  Usage: python -m core.rag.ingest

Idempotent: a document whose slug and version are unchanged (and already has chunks) is skipped,
so re-running costs no embedding calls. A changed version replaces that document's chunks.
"""

import asyncio
from pathlib import Path

import asyncpg
import numpy as np
from openai import AsyncOpenAI

from core.config.settings import get_settings
from core.db.pool import create_pool
from core.rag.chunker import chunk_markdown, parse_doc
from core.rag.embeddings import Embedder, OpenAIEmbedder

POLICIES = Path(__file__).resolve().parents[2] / "data" / "policies"


async def ingest(pool: asyncpg.Pool, embedder: Embedder, folder: Path = POLICIES) -> int:
    total = 0
    for path in sorted(folder.glob("*.md")):  # noqa: ASYNC240 - offline batch job, 10 small files
        doc = parse_doc(path)
        async with pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow("SELECT id, version FROM documents WHERE slug = $1", doc.slug)
            if row and row["version"] == doc.version:
                n = await conn.fetchval("SELECT count(*) FROM chunks WHERE document_id = $1", row["id"])
                if n:
                    total += n
                    continue
            chunks = chunk_markdown(doc)
            vectors = await embedder.embed([c.embed_text for c in chunks])
            doc_id = await conn.fetchval(
                """INSERT INTO documents (slug, title, doc_type, applies_to_tiers, version, effective_date)
                   VALUES ($1, $2, $3, $4, $5, $6::text::date)
                   ON CONFLICT (slug) DO UPDATE SET title = EXCLUDED.title, doc_type = EXCLUDED.doc_type,
                     applies_to_tiers = EXCLUDED.applies_to_tiers, version = EXCLUDED.version,
                     effective_date = EXCLUDED.effective_date
                   RETURNING id""",
                doc.slug,
                doc.title,
                doc.doc_type,
                list(doc.applies_to_tiers),
                doc.version,
                doc.effective_date,
            )
            await conn.execute("DELETE FROM chunks WHERE document_id = $1", doc_id)
            await conn.executemany(
                """INSERT INTO chunks (id, document_id, ordinal, heading_path, content, token_count,
                                       applies_to_tiers, embedding)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8)""",
                [
                    (
                        c.id,
                        doc_id,
                        c.ordinal,
                        c.heading_path,
                        c.content,
                        c.token_count,
                        list(c.applies_to_tiers),
                        np.array(v, dtype=np.float32),
                    )
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )
            total += len(chunks)
    return total


async def _main() -> None:
    s = get_settings()
    pool = await create_pool(s.database_url)
    n = await ingest(pool, OpenAIEmbedder(AsyncOpenAI(api_key=s.openai_api_key), s.embed_model))
    await pool.close()
    print(f"ingest: {n} chunks")


if __name__ == "__main__":
    asyncio.run(_main())
