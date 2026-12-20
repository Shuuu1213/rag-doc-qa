# -*- coding: utf-8 -*-
"""快速检查 .env 里的对话与 Embedding 接口是否可用。"""

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.embeddings import embed_texts  # noqa: E402
from app.llm import complete_chat  # noqa: E402


def safe_model(value: str) -> str:
    """避免把误填进模型字段的 API Key 打印到屏幕上。"""
    if value.startswith("sk-"):
        return "【疑似 API Key，已隐藏；请修正 .env 的 MODEL 字段】"
    return value


async def main() -> None:
    print("LLM base:", settings.llm_base_url)
    print("LLM model:", safe_model(settings.llm_model))
    print("LLM_API_KEY:", "已设置" if settings.llm_api_key else "未设置")
    print("Embedding base:", settings.embedding_base_url)
    print("Embedding model:", safe_model(settings.embedding_model))
    print("EMBEDDING_API_KEY:", "已设置" if settings.embedding_api_key else "未设置")

    if not settings.embedding_api_key:
        print("Embedding FAILED: EMBEDDING_API_KEY 未设置，请在 .env 中配置")
    elif settings.embedding_model.startswith("sk-"):
        print("Embedding FAILED: EMBEDDING_MODEL 字段填成了 API Key，请修正 .env")
    else:
        try:
            vecs = await embed_texts(["测试文本"])
            print("Embedding OK, dim =", len(vecs[0]))
        except Exception as exc:  # noqa: BLE001
            print("Embedding FAILED:", exc)

    if not settings.llm_api_key:
        print("Chat FAILED: LLM_API_KEY 未设置，请在 .env 中配置")
    elif settings.llm_model.startswith("sk-"):
        print("Chat FAILED: LLM_MODEL 字段填成了 API Key，请修正 .env")
    else:
        try:
            reply = await complete_chat(
                [
                    {"role": "system", "content": "你是一个简洁的助手。"},
                    {"role": "user", "content": "用一句话回答：什么是 RAG？"},
                ],
                max_tokens=100,
            )
            print("Chat OK:", reply.strip())
        except Exception as exc:  # noqa: BLE001
            print("Chat FAILED:", exc)


if __name__ == "__main__":
    asyncio.run(main())
