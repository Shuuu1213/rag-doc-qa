# -*- coding: utf-8 -*-
"""核心逻辑的离线测试：不调用外部 API。"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.pdf_utils import chunk_text, clean_text  # noqa: E402
from app.vector_store import VectorStore  # noqa: E402


class ChunkTests(unittest.TestCase):
    def test_clean_text(self):
        self.assertEqual(clean_text("a   b\n\n\n\nc"), "a b\n\nc")

    def test_short_text_single_chunk(self):
        text = "这是一个短文档。"
        self.assertEqual(chunk_text(text, 500, 50), [text])

    def test_chunk_size_and_overlap(self):
        text = "。".join(f"第{i}段内容" for i in range(200))
        chunks = chunk_text(text, 100, 20)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 100 for c in chunks))
        self.assertGreater(len(chunks), 5)

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_text("abc", 10, 10)


class VectorStoreTests(unittest.TestCase):
    def test_search_returns_most_similar(self):
        chunks = [
            {"id": 0, "page": 1, "text": "脑卒中"},
            {"id": 1, "page": 2, "text": "RAG"},
        ]
        store = VectorStore(chunks, [[1.0, 0.0], [0.0, 1.0]])
        result = store.search([0.99, 0.01], k=1)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["chunk"]["text"], "脑卒中")
        self.assertGreater(result[0]["score"], 0.99)


if __name__ == "__main__":
    unittest.main()
