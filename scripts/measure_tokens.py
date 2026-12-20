# -*- coding: utf-8 -*-
"""对比“整篇文档上下文”与“RAG 检索片段”的 prompt token 消耗。

用法：
    python scripts/measure_tokens.py --doc-id <doc_id> --questions eval/questions.json

需要先启动 FastAPI 并完成建索引；脚本直接读取 data/index 下的索引和正文。
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.rag import build_messages, retrieve  # noqa: E402
from app.vector_store import VectorStore  # noqa: E402


def count_tokens(enc, messages: list[dict[str, str]]) -> int:
    # 简化统计：只计算 message 文本内容，不含协议层的少量开销
    return sum(len(enc.encode(m.get("content", ""))) for m in messages)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc-id", required=True)
    parser.add_argument("--questions", default="eval/questions.json")
    args = parser.parse_args()

    q_path = Path(args.questions)
    if not q_path.exists():
        raise SystemExit(f"找不到 {q_path}，请先把 questions.template.json 复制成 questions.json 并填 30 条问题")
    questions = json.loads(q_path.read_text(encoding="utf-8"))
    if isinstance(questions, dict):
        questions = questions.get("questions", [])

    index_dir = settings.data_dir / "index"
    store = VectorStore.load(index_dir / f"{args.doc_id}.faiss", index_dir / f"{args.doc_id}.json")
    full_text = (index_dir / f"{args.doc_id}.txt").read_text(encoding="utf-8")
    enc = tiktoken.get_encoding("cl100k_base")

    base_counts, rag_counts = [], []
    for item in questions:
        q = item["question"] if isinstance(item, dict) else str(item)
        results = await retrieve(store, q)
        rag_messages = build_messages(q, [r["chunk"] for r in results])
        base_messages = build_messages(q, [{"page": 1, "text": full_text}])
        base_counts.append(count_tokens(enc, base_messages))
        rag_counts.append(count_tokens(enc, rag_messages))

    if not questions:
        raise SystemExit("问题列表为空")

    base_avg = sum(base_counts) / len(base_counts)
    rag_avg = sum(rag_counts) / len(rag_counts)
    reduction = (base_avg - rag_avg) / base_avg * 100 if base_avg else 0
    print(f"问题数: {len(questions)}")
    print(f"整篇上下文平均 prompt tokens: {base_avg:.1f}")
    print(f"RAG 检索片段平均 prompt tokens: {rag_avg:.1f}")
    print(f"平均降低: {reduction:.1f}%")
    print("注意：cl100k_base 只是近似 tokenizer；同一 tokenizer 下的相对比较有效，绝对 token 数可能因模型而异。")


if __name__ == "__main__":
    asyncio.run(main())
