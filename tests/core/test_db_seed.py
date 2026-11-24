from datetime import UTC, datetime, timedelta

import asyncpg

EXPECTED = {
    "free.fiona@example.com": ("free", "active", "1111"),
    "pro.priya@example.com": ("pro", "active", "2222"),
    "ent.eli@example.com": ("enterprise", "active", "3333"),
    "pro.expired.omar@example.com": ("pro", "expired", "4444"),
    "suspended.sam@example.com": ("pro", "suspended", "5555"),
}


async def test_five_personas_seeded(pool: asyncpg.Pool) -> None:
    rows = await pool.fetch(
        "SELECT email, tier::text, contract_status::text, verification_pin FROM customers"
    )
    got = {r["email"]: (r["tier"], r["contract_status"], r["verification_pin"]) for r in rows}
    assert got == EXPECTED


async def test_priya_order(pool: asyncpg.Pool) -> None:
    row = await pool.fetchrow(
        "SELECT o.amount_cents, o.purchased_at, c.email FROM orders o "
        "JOIN customers c ON c.id = o.customer_id WHERE o.id = 'ORD-1182'"
    )
    assert row is not None
    assert row["email"] == "pro.priya@example.com"
    assert row["amount_cents"] == 7900
    age = datetime.now(UTC) - row["purchased_at"]
    assert timedelta(days=9) <= age <= timedelta(days=11)


async def test_vector_extension_and_chunk_table(pool: asyncpg.Pool) -> None:
    ext = await pool.fetchval("SELECT extname FROM pg_extension WHERE extname = 'vector'")
    assert ext == "vector"
    cols = {
        r["column_name"]
        for r in await pool.fetch(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'chunks'"
        )
    }
    assert {"embedding", "tsv", "applies_to_tiers", "heading_path"} <= cols
