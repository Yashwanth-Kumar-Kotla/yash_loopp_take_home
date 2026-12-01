"""Embeddings for ingest and search, with an in-process cache so a repeated query skips the API call."""

from collections import OrderedDict
from typing import Protocol

from openai import AsyncOpenAI


class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    """OpenAI embeddings with a small in-process LRU, so repeated queries skip the ~100 ms API call."""

    def __init__(self, client: AsyncOpenAI, model: str, cache_size: int = 1024, batch: int = 64) -> None:
        self._client = client
        self._model = model
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_size = cache_size
        self._batch = batch
        self.tokens_used = 0

    async def embed(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        for i in range(0, len(missing), self._batch):
            part = missing[i : i + self._batch]
            resp = await self._client.embeddings.create(model=self._model, input=part)
            self.tokens_used += resp.usage.total_tokens
            for t, d in zip(part, resp.data, strict=True):
                self._put(t, d.embedding)
        out = []
        for t in texts:
            self._cache.move_to_end(t)
            out.append(self._cache[t])
        return out

    def _put(self, key: str, value: list[float]) -> None:
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
