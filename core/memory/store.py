"""Shared conversation memory (spec §7.5). Postgres is the single source of truth, so chat (api process)
and voice (voice-agent process) see the same history and facts, and switching modes keeps context.

- messages: every user / assistant / tool message, with its mode (text | voice)
- sessions.state: {"facts": SessionFacts, "chaos": ChaosFlags, "summarized_upto": message id}
- sessions.summary: rolling summary of messages older than the 12-message window
- turns: one row per turn_id, so a retried request returns the stored outcome instead of re-running
"""

import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal, Protocol

import asyncpg
from pydantic import BaseModel

from core.chaos import ChaosFlags
from core.tools.schemas import SessionFacts

WINDOW = 12
Mode = Literal["text", "voice"]


class SessionBusy(Exception):
    """Another turn is already running for this session (second tab, or voice and chat at once)."""


class SessionNotFound(Exception):
    pass


class StoredMessage(BaseModel):
    role: Literal["user", "assistant", "tool"]
    mode: Mode
    content: str = ""
    tool_name: str | None = None
    tool_call_id: str | None = None
    tool_args: dict[str, Any] | None = None
    tool_result: dict[str, Any] | None = None
    interrupted: bool = False

    def to_openai(self) -> dict[str, Any]:
        if self.role == "tool":
            return {
                "role": "tool",
                "tool_call_id": self.tool_call_id,
                "content": json.dumps(self.tool_result or {}),
            }
        if self.role == "assistant" and self.tool_name:
            return {
                "role": "assistant",
                "content": self.content or None,
                "tool_calls": [
                    {
                        "id": self.tool_call_id,
                        "type": "function",
                        "function": {"name": self.tool_name, "arguments": json.dumps(self.tool_args or {})},
                    }
                ],
            }
        content = self.content + (" [interrupted by the customer]" if self.interrupted else "")
        return {"role": self.role, "content": content}


class ConversationContext(BaseModel):
    summary: str
    messages: list[StoredMessage]
    facts: SessionFacts
    chaos: ChaosFlags
    escalated: bool = False


class TurnRecord(BaseModel):
    turn_id: str
    status: str
    outcome: dict[str, Any] | None


class Summarizer(Protocol):
    async def summarize(self, previous: str, transcript: str) -> str: ...


def _trim_window(msgs: list[StoredMessage]) -> list[StoredMessage]:
    """Drop leading tool results whose assistant tool-call fell outside the window (OpenAI rejects
    a tool message without its preceding tool call). Everything else is kept."""
    i = 0
    while i < len(msgs) and msgs[i].role == "tool":
        i += 1
    return msgs[i:]


class MemoryStore:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self.pool = pool

    async def create_session(self) -> str:
        return str(await self.pool.fetchval("INSERT INTO sessions DEFAULT VALUES RETURNING id"))

    async def exists(self, session_id: str) -> bool:
        return bool(
            await self.pool.fetchval("SELECT EXISTS (SELECT 1 FROM sessions WHERE id = $1::uuid)", session_id)
        )

    async def load(self, session_id: str) -> ConversationContext:
        s = await self.pool.fetchrow(
            "SELECT state, summary, escalated FROM sessions WHERE id = $1::uuid", session_id
        )
        if s is None:
            raise SessionNotFound(session_id)
        rows = await self.pool.fetch(
            """SELECT * FROM (SELECT * FROM messages WHERE session_id = $1::uuid ORDER BY id DESC LIMIT $2) t
               ORDER BY id""",
            session_id,
            WINDOW,
        )
        state = s["state"] or {}
        return ConversationContext(
            summary=s["summary"],
            messages=_trim_window([self._row(r) for r in rows]),
            facts=SessionFacts.model_validate(state.get("facts", {})),
            chaos=ChaosFlags.model_validate(state.get("chaos", {})),
            escalated=s["escalated"],
        )

    async def all_messages(self, session_id: str) -> list[StoredMessage]:
        rows = await self.pool.fetch(
            "SELECT * FROM messages WHERE session_id = $1::uuid ORDER BY id", session_id
        )
        return [self._row(r) for r in rows]

    @staticmethod
    def _row(r: asyncpg.Record) -> StoredMessage:
        return StoredMessage(
            role=r["role"],
            mode=r["mode"],
            content=r["content"],
            tool_name=r["tool_name"],
            tool_call_id=r["tool_call_id"],
            tool_args=r["tool_args"],
            tool_result=r["tool_result"],
            interrupted=r["interrupted"],
        )

    async def append(self, session_id: str, turn_id: str, msg: StoredMessage) -> int:
        return int(
            await self.pool.fetchval(
                """INSERT INTO messages (session_id, turn_id, role, mode, content, tool_name, tool_call_id,
                                     tool_args, tool_result, interrupted)
               VALUES ($1::uuid, $2::uuid, $3, $4, $5, $6, $7, $8, $9, $10) RETURNING id""",
                session_id,
                turn_id,
                msg.role,
                msg.mode,
                msg.content,
                msg.tool_name,
                msg.tool_call_id,
                msg.tool_args,
                msg.tool_result,
                msg.interrupted,
            )
        )

    async def mark_last_assistant_interrupted(self, session_id: str, turn_id: str, spoken_text: str) -> None:
        await self.pool.execute(
            """UPDATE messages SET interrupted = true, content = $3
               WHERE id = (SELECT id FROM messages WHERE session_id = $1::uuid AND turn_id = $2::uuid
                           AND role = 'assistant' AND tool_name IS NULL ORDER BY id DESC LIMIT 1)""",
            session_id,
            turn_id,
            spoken_text,
        )

    async def mask_in_session(self, session_id: str, secret: str) -> None:
        """Scrub a used secret (PIN) from every user message of the session (it may have been said in an
        earlier turn, e.g. before a voice read-back)."""
        if not secret.isdigit():
            return
        await self.pool.execute(
            r"""UPDATE messages SET content = regexp_replace(content, '\m' || $2 || '\M', '****', 'g')
               WHERE session_id = $1::uuid AND role = 'user'""",
            session_id,
            secret,
        )

    async def mask_in_turn(self, session_id: str, turn_id: str, secret: str) -> None:
        """Replace a used secret (the support PIN) in this turn's user messages with ****."""
        if not secret.isdigit():
            return
        await self.pool.execute(
            r"""UPDATE messages SET content = regexp_replace(content, '\m' || $3 || '\M', '****', 'g')
               WHERE session_id = $1::uuid AND turn_id = $2::uuid AND role = 'user'""",
            session_id,
            turn_id,
            secret,
        )

    async def _set_state_key(self, session_id: str, key: str, value: dict[str, Any]) -> None:
        await self.pool.execute(
            "UPDATE sessions SET state = jsonb_set(state, ARRAY[$2::text], $3::jsonb) WHERE id = $1::uuid",
            session_id,
            key,
            value,
        )

    async def save_facts(self, session_id: str, facts: SessionFacts) -> None:
        await self._set_state_key(session_id, "facts", facts.model_dump(mode="json"))

    async def save_chaos(self, session_id: str, chaos: ChaosFlags) -> None:
        await self._set_state_key(session_id, "chaos", chaos.model_dump(mode="json"))

    async def clear_chaos_flags(self, session_id: str, flags: set[str]) -> None:
        """Atomically turn OFF only the given flags, so flags armed concurrently (mid-turn) survive."""
        for flag in sorted(flags):
            await self.pool.execute(
                """UPDATE sessions SET state = jsonb_set(state, ARRAY['chaos', $2::text], 'false'::jsonb)
                   WHERE id = $1::uuid AND state ? 'chaos'""",
                session_id,
                flag,
            )

    async def set_mode(self, session_id: str, mode: Mode) -> None:
        await self.pool.execute("UPDATE sessions SET mode = $2 WHERE id = $1::uuid", session_id, mode)

    async def add_tokens(self, session_id: str, tokens: int) -> int:
        return int(
            await self.pool.fetchval(
                "UPDATE sessions SET token_budget_used = token_budget_used + $2 WHERE id = $1::uuid "
                "RETURNING token_budget_used",
                session_id,
                tokens,
            )
        )

    async def tokens_used(self, session_id: str) -> int:
        return int(
            await self.pool.fetchval("SELECT token_budget_used FROM sessions WHERE id = $1::uuid", session_id)
            or 0
        )

    @asynccontextmanager
    async def turn_lock(self, session_id: str) -> AsyncIterator[None]:
        """One turn at a time per session. The advisory lock is held by one pooled connection for the
        whole turn, and the database releases it automatically if the process dies."""
        key = uuid.UUID(session_id).int & 0x7FFF_FFFF_FFFF_FFFF  # 63-bit, stable
        async with self.pool.acquire() as conn:
            if not await conn.fetchval("SELECT pg_try_advisory_lock($1)", key):
                raise SessionBusy(session_id)
            try:
                yield
            finally:
                await conn.execute("SELECT pg_advisory_unlock($1)", key)

    async def begin_turn(self, turn_id: str, session_id: str) -> TurnRecord | None:
        """None → new turn, go ahead. A TurnRecord → this turn_id was seen before (a client retry)."""
        inserted = await self.pool.fetchval(
            "INSERT INTO turns (turn_id, session_id) VALUES ($1::uuid, $2::uuid) "
            "ON CONFLICT (turn_id) DO NOTHING RETURNING turn_id",
            turn_id,
            session_id,
        )
        if inserted is not None:
            return None
        r = await self.pool.fetchrow("SELECT status, outcome FROM turns WHERE turn_id = $1::uuid", turn_id)
        return TurnRecord(turn_id=turn_id, status=r["status"], outcome=r["outcome"])

    async def finish_turn(self, turn_id: str, outcome: dict[str, Any], status: str = "done") -> None:
        await self.pool.execute(
            "UPDATE turns SET status = $2, outcome = $3 WHERE turn_id = $1::uuid", turn_id, status, outcome
        )

    async def maybe_summarize(self, session_id: str, summarizer: Summarizer) -> None:
        """Fold messages that fell out of the 12-message window into sessions.summary (run in background)."""
        s = await self.pool.fetchrow("SELECT state, summary FROM sessions WHERE id = $1::uuid", session_id)
        upto = int((s["state"] or {}).get("summarized_upto", 0))
        rows = await self.pool.fetch(
            """SELECT id, role, content FROM messages WHERE session_id = $1::uuid AND id > $2
                 AND id < COALESCE((SELECT min(id) FROM (SELECT id FROM messages WHERE session_id = $1::uuid
                                    ORDER BY id DESC LIMIT $3) w), 0)
                 AND role <> 'tool' AND content <> ''
               ORDER BY id""",
            session_id,
            upto,
            WINDOW,
        )
        if not rows:
            return
        transcript = "\n".join(f"{r['role']}: {r['content']}" for r in rows)
        summary = await summarizer.summarize(s["summary"], transcript)
        await self.pool.execute(
            "UPDATE sessions SET summary = $2, "
            "state = jsonb_set(state, '{summarized_upto}', to_jsonb($3::bigint)) WHERE id = $1::uuid",
            session_id,
            summary,
            rows[-1]["id"],
        )
