# -*- coding: utf-8 -*-
"""离线演示：不需要 API Key，验证切分 + 向量检索逻辑。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pdf_utils import chunk_text  # noqa: E402
from app.vector_store import VectorStore  # noqa: E402

text = """
南昌大学计算机科学与技术专业重视工程实践。文档问答系统一般包含上传、解析、切分、向量化、检索、生成六个环节。
RAG 的核心是先检索相关片段，再把片段作为上下文交给大模型回答。
""".strip()

chunks = chunk_text(text, chunk_size=60, overlap=10)
print("chunks:", len(chunks))
for i, c in enumerate(chunks):
    print(i, len(c), c[:40])

# 假数据，仅用于验证 FAISS 检索方向
vectors = [[1.0, 0.0], [0.8, 0.2]][: len(chunks)]
if len(chunks) < 2:
    vectors = [[1.0, 0.0]] * len(chunks)
store = VectorStore([{"id": i, "page": 1, "text": c} for i, c in enumerate(chunks)], vectors)
print(store.search([1.0, 0.0], k=1))
