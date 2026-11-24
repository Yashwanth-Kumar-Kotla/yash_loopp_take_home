import os
from collections.abc import AsyncIterator

import asyncpg
import pytest

TEST_DB = os.environ.get("DATABASE_URL_TEST", "postgresql://postgres:postgres@localhost:55432/support_test")


@pytest.fixture
async def pool() -> AsyncIterator[asyncpg.Pool]:
    """Fresh schema + seed per test. Skips if no test Postgres is reachable."""
    from core.db.migrate import migrate
    from core.db.pool import create_pool

    try:
        p = await create_pool(TEST_DB)
    except (OSError, asyncpg.PostgresError) as e:
        pytest.skip(f"test database unavailable: {e}")
    await migrate(p, seed=True, reset=True)
    try:
        yield p
    finally:
        await p.close()
