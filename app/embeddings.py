# -*- coding: utf-8 -*-
"""调用 OpenAI 兼容的 Embedding 接口。"""

from __future__ import annotations

import asyncio

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError

from app.config import settings


def _retryable(exc: Exception) -> bool:
    if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code >= 500
    return False


async def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    if not texts:
        return []
    if not settings.embedding_api_key:
        raise RuntimeError("EMBEDDING_API_KEY 未设置，请在 .env 中配置")
    if settings.embedding_model.startswith("sk-"):
        raise RuntimeError("EMBEDDING_MODEL 里填的像是 API Key，请检查 .env")

    client = AsyncOpenAI(
        base_url=settings.embedding_base_url,
        api_key=settings.embedding_api_key,
        timeout=settings.request_timeout,
    )
    vectors: list[list[float]] = []
    try:
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            for attempt in range(settings.max_retries + 1):
                try:
                    response = await client.embeddings.create(
                        model=settings.embedding_model,
                        input=batch,
                    )
                    vectors.extend(item.embedding for item in response.data)
                    break
                except Exception as exc:  # noqa: BLE001
                    if not _retryable(exc) or attempt >= settings.max_retries:
                        raise
                    await asyncio.sleep(2 ** attempt)
    finally:
        await client.close()

    if len(vectors) != len(texts):
        raise RuntimeError(f"embedding count mismatch: got {len(vectors)}, expected {len(texts)}")
    return vectors
