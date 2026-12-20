# -*- coding: utf-8 -*-
"""FAISS 向量索引：小规模场景用 IndexFlatIP（余弦相似度）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np


class VectorStore:
    def __init__(self, chunks: list[dict[str, Any]], vectors: np.ndarray):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        if len(chunks) == 0:
            raise ValueError("cannot build an empty index")

        arr = np.asarray(vectors, dtype="float32")
        if arr.ndim != 2:
            raise ValueError("vectors must be a 2-D array")
        faiss.normalize_L2(arr)
        self.dim = arr.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(arr)
        self.chunks = chunks

    def search(self, query_vector: np.ndarray, k: int = 4) -> list[dict[str, Any]]:
        q = np.asarray([query_vector], dtype="float32")
        faiss.normalize_L2(q)
        k = min(k, self.index.ntotal)
        scores, ids = self.index.search(q, k)
        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue
            results.append({"chunk": self.chunks[int(idx)], "score": float(score)})
        return results

    def save(self, faiss_path: Path, chunks_path: Path) -> None:
        faiss_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(faiss_path))
        chunks_path.write_text(json.dumps(self.chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, faiss_path: Path, chunks_path: Path) -> "VectorStore":
        if not faiss_path.exists() or not chunks_path.exists():
            raise FileNotFoundError("index not found; please call /documents/{doc_id}/index first")
        index = faiss.read_index(str(faiss_path))
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        obj = cls.__new__(cls)
        obj.index = index
        obj.dim = index.d
        obj.chunks = chunks
        return obj
