# -*- coding: utf-8 -*-
"""RAG 的检索、Prompt 构造与 SSE 工具函数。"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from app.config import settings
from app.embeddings import embed_texts
from app.vector_store import VectorStore

SYSTEM_PROMPT = """你是一个严谨的文档问答助手。请遵守：
1. 只能依据用户提供的资料回答，不要使用资料之外的知识。
2. 如果资料不足以回答，直接说“根据提供的资料无法回答”，不要猜测。
3. 引用资料时，在相应句子后标注编号，例如 [1]、[2]。
4. 用简洁、清晰的中文回答；可以分点，但不要编造数据或出处。"""


def cache_key(doc_id: str, question: str) -> str:
    normalized = " ".join(question.strip().lower().split())
    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()
    return f"rag:{doc_id}:{digest}"


def build_messages(question: str, chunks: list[dict[str, Any]]) -> list[dict[str, str]]:
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        lines.append(f"[{i}]（第 {chunk['page']} 页）\n{chunk['text']}")
    context = "\n\n".join(lines)
    user = (
        f"资料：\n{context}\n\n"
        f"问题：{question}\n\n"
        "请只根据上面的资料回答，并在相关句子后标注引用编号 [1]、[2]。"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def citations_from_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for i, item in enumerate(results, start=1):
        chunk = item["chunk"]
        items.append(
            {
                "index": i,
                "page": chunk.get("page"),
                "score": round(float(item.get("score", 0.0)), 4),
                "snippet": chunk.get("text", "")[:160],
            }
        )
    return items


async def retrieve(store: VectorStore, question: str, k: int | None = None) -> list[dict[str, Any]]:
    vectors = await embed_texts([question])
    return store.search(vectors[0], k=k or settings.top_k)


def sse(data: dict[str, Any]) -> str:
    """把事件编码成 SSE 帧。"""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
