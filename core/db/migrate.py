"""Apply schema (and optionally demo seed).  Usage: python -m core.db.migrate [--seed] [--reset]"""

import argparse
import asyncio
from pathlib import Path

import asyncpg

from core.config.settings import get_settings
from core.db.pool import create_pool

HERE = Path(__file__).parent

# Additive, idempotent changes for databases created before a column existed.
UPGRADES = [
    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE spans ADD COLUMN IF NOT EXISTS seq BIGSERIAL",
    "CREATE INDEX IF NOT EXISTS spans_session_seq_idx ON spans (session_id, seq)",
    "ALTER TABLE turns DROP CONSTRAINT IF EXISTS turns_status_check",
    "ALTER TABLE turns ADD CONSTRAINT turns_status_check "
    "CHECK (status IN ('running', 'done', 'failed', 'interrupted'))",
]


async def migrate(pool: asyncpg.Pool, *, seed: bool = False, reset: bool = False) -> None:
    async with pool.acquire() as conn:
        if reset:
            await conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public;")
        exists = await conn.fetchval("SELECT to_regclass('public.customers') IS NOT NULL")
        if not exists:
            await conn.execute((HERE / "schema.sql").read_text())
        for stmt in UPGRADES:
            await conn.execute(stmt)
        if seed:
            has_rows = await conn.fetchval("SELECT EXISTS (SELECT 1 FROM customers)")
            if not has_rows:
                await conn.execute((HERE / "seed.sql").read_text())
    # Connections opened before the extension existed lack the vector codec: recycle them.
    await pool.expire_connections()


async def _main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", action="store_true")
    p.add_argument("--reset", action="store_true")
    a = p.parse_args()
    pool = await create_pool(get_settings().database_url)
    await migrate(pool, seed=a.seed, reset=a.reset)
    await pool.close()
    print("migrate: ok")


if __name__ == "__main__":
    asyncio.run(_main())
