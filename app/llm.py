# -*- coding: utf-8 -*-
"""调用 OpenAI 兼容的对话接口，支持流式与非流式、超时重试。"""

from __future__ import annotations

import asyncio
from typing import AsyncIterator

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError

from app.config import settings


def _retryable(exc: Exception) -> bool:
    if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code >= 500
    return False


def _client() -> AsyncOpenAI:
    if not settings.llm_api_key:
        raise RuntimeError("LLM_API_KEY 未设置，请在 .env 中配置")
    if settings.llm_model.startswith("sk-"):
        raise RuntimeError("LLM_MODEL 里填的像是 API Key，请检查 .env：模型名应为 deepseek-chat 或 Qwen/Qwen2.5-7B-Instruct")
    return AsyncOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=settings.request_timeout,
    )


async def stream_chat(messages: list[dict[str, str]]) -> AsyncIterator[str]:
    client = _client()
    started = False
    try:
        for attempt in range(settings.max_retries + 1):
            try:
                stream = await client.chat.completions.create(
                    model=settings.llm_model,
                    messages=messages,
                    temperature=0.2,
                    max_tokens=800,
                    stream=True,
                )
                async for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta.content
                    if delta:
                        started = True
                        yield delta
                return
            except Exception as exc:  # noqa: BLE001
                # 已经输出部分内容后不重试，避免重复拼接
                if started or not _retryable(exc) or attempt >= settings.max_retries:
                    raise
                await asyncio.sleep(2 ** attempt)
    finally:
        await client.close()


async def complete_chat(messages: list[dict[str, str]], max_tokens: int = 800) -> str:
    client = _client()
    try:
        for attempt in range(settings.max_retries + 1):
            try:
                response = await client.chat.completions.create(
                    model=settings.llm_model,
                    messages=messages,
                    temperature=0.2,
                    max_tokens=max_tokens,
                    stream=False,
                )
                if not response.choices:
                    return ""
                return response.choices[0].message.content or ""
            except Exception as exc:  # noqa: BLE001
                if not _retryable(exc) or attempt >= settings.max_retries:
                    raise
                await asyncio.sleep(2 ** attempt)
    finally:
        await client.close()
    return ""
