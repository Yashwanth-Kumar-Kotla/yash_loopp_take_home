"""The asyncpg connection pool. Connections decode JSONB to Python objects; vectors go as text literals."""

import json

import asyncpg


async def _init(conn: asyncpg.Connection) -> None:
    # Only the JSONB codec. Vectors travel as text literals cast with ::vector in SQL (see
    # retriever.vector_literal), so nothing depends on the pgvector codec being registered per connection.
    await conn.set_type_codec("jsonb", encoder=json.dumps, decoder=json.loads, schema="pg_catalog")


async def create_pool(dsn: str, min_size: int = 1, max_size: int = 10) -> asyncpg.Pool:
    pool = await asyncpg.create_pool(dsn, min_size=min_size, max_size=max_size, init=_init, timeout=5)
    assert pool is not None
    return pool
