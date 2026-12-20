# -*- coding: utf-8 -*-
"""Redis 缓存；不可用时退回进程内缓存，保证项目仍然能跑。"""

from __future__ import annotations

import json
import logging
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)


class Cache:
    def __init__(self) -> None:
        self._redis = None
        self._memory: dict[str, str] = {}

    async def connect(self) -> None:
        try:
            from redis.asyncio import Redis

            client = Redis.from_url(settings.redis_url, encoding="utf-8", decode_responses=True)
            await client.ping()
            self._redis = client
            logger.info("Redis connected: %s", settings.redis_url)
        except Exception as exc:  # noqa: BLE001
            self._redis = None
            logger.warning("Redis unavailable, fallback to in-memory cache: %s", exc)

    async def get_json(self, key: str) -> dict[str, Any] | None:
        raw = None
        if self._redis is not None:
            try:
                raw = await self._redis.get(key)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Redis get failed, using memory: %s", exc)
        if raw is None:
            raw = self._memory.get(key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    async def set_json(self, key: str, value: dict[str, Any]) -> None:
        raw = json.dumps(value, ensure_ascii=False)
        if self._redis is not None:
            try:
                await self._redis.set(key, raw, ex=settings.redis_ttl)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Redis set failed, using memory: %s", exc)
        self._memory[key] = raw

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
