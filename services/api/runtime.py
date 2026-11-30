"""Builds the production dependency graph once per process (FastAPI lifespan)."""

import logging
from pathlib import Path

from openai import AsyncOpenAI

from core.config.rules import load_rules
from core.config.settings import Settings
from core.db.pool import create_pool
from core.llm.client import LLMClient
from core.memory.store import MemoryStore
from core.orchestrator import prompts
from core.orchestrator.guards import LLMSummarizer
from core.orchestrator.run import Deps
from core.pricing import load_pricing
from core.rag.embeddings import OpenAIEmbedder
from core.rag.retriever import Retriever
from core.tracing.tracer import db_sink

ROOT = Path(__file__).resolve().parents[2]


async def build_deps(settings: Settings) -> Deps:
    pool = await create_pool(settings.database_url, min_size=2, max_size=20)
    openai = AsyncOpenAI(api_key=settings.openai_api_key, max_retries=0)  # our client owns retry policy
    llm = LLMClient(openai, model=settings.llm_model, fallback_model=settings.llm_fallback_model)
    embedder = OpenAIEmbedder(openai, settings.embed_model)
    refund_queries = [prompts.REFUND_POLICY_QUERY.format(plan=p) for p in prompts.REFUND_POLICY_PLANS]
    try:  # the refund-policy queries are fixed strings: embed them once so no refund turn waits on it
        await embedder.embed(refund_queries)
    except Exception:  # noqa: BLE001 - a warm cache is an optimisation; startup must not depend on it
        logging.getLogger(__name__).warning("embedding warm-up failed; queries will embed on first use")
    retriever = Retriever(pool, embedder, settings.tau_lo, settings.tau_hi)
    return Deps(
        pool=pool,
        llm=llm,
        store=MemoryStore(pool),
        retriever=retriever,
        rules=load_rules(ROOT / "data" / "policy_rules.yaml"),
        pricing=load_pricing(ROOT / "pricing.yaml"),
        classifier_model=settings.classifier_model,
        tracer_sinks=[db_sink(pool)],
        summarizer=LLMSummarizer(llm, settings.classifier_model),
    )
