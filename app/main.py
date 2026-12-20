# -*- coding: utf-8 -*-
"""FastAPI 入口：上传、建索引、流式问答、历史四个核心接口。"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.cache import Cache
from app.config import settings
from app.embeddings import embed_texts
from app.history import add_message, get_history, init_db
from app.llm import stream_chat
from app.pdf_utils import chunk_text, extract_pages
from app.rag import build_messages, cache_key, citations_from_results, retrieve, sse
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

DATA_DIR = settings.data_dir
DOCS_DIR = DATA_DIR / "docs"
INDEX_DIR = DATA_DIR / "index"
STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

cache = Cache()


@asynccontextmanager
async def lifespan(_: FastAPI):
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    init_db()
    await cache.connect()
    yield
    await cache.close()


app = FastAPI(title="RAG 文档问答助手", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    doc_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=2000)
    session_id: Optional[str] = Field(default=None, max_length=64)


def _safe_doc_id(doc_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", doc_id):
        raise HTTPException(status_code=400, detail="doc_id 格式不正确")
    return doc_id


def _pdf_path(doc_id: str):
    return DOCS_DIR / f"{_safe_doc_id(doc_id)}.pdf"


def _index_paths(doc_id: str):
    safe = _safe_doc_id(doc_id)
    return INDEX_DIR / f"{safe}.faiss", INDEX_DIR / f"{safe}.json"


def _load_store(doc_id: str) -> VectorStore:
    faiss_path, chunks_path = _index_paths(doc_id)
    if not faiss_path.exists() or not chunks_path.exists():
        raise HTTPException(status_code=404, detail="文档尚未建索引，请先调用 /documents/{doc_id}/index")
    return VectorStore.load(faiss_path, chunks_path)


def _sse_headers() -> dict[str, str]:
    return {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }


@app.get("/", include_in_schema=False)
async def index_page():
    page = STATIC_DIR / "index.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="前端页面不存在")
    return FileResponse(page)


@app.get("/health")
async def health():
    return {"status": "ok", "llm_model": settings.llm_model, "embedding_model": settings.embedding_model}


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="目前只支持 PDF 文件")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="文件为空")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="文件太大（上限 20MB）")

    doc_id = uuid.uuid4().hex
    path = DOCS_DIR / f"{doc_id}.pdf"
    path.write_bytes(content)
    meta = {"doc_id": doc_id, "filename": file.filename, "size": len(content)}
    (DOCS_DIR / f"{doc_id}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


@app.post("/documents/{doc_id}/index")
async def index_document(doc_id: str):
    """同步解析 + 调 embedding + 建 FAISS 索引。演示项目用同步最直观。"""
    pdf_path = _pdf_path(doc_id)
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="文档不存在")

    try:
        pages = extract_pages(pdf_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("PDF parse failed: %s", exc)
        raise HTTPException(status_code=400, detail="PDF 解析失败，请确认文件是完整的文字型 PDF") from exc
    if not pages:
        raise HTTPException(status_code=400, detail="PDF 中没有可提取的文本（可能是扫描件，需要 OCR）")

    chunks: list[dict] = []
    for page, text in pages:
        for piece in chunk_text(text, settings.chunk_size, settings.chunk_overlap):
            chunks.append({"id": len(chunks), "page": page, "text": piece})

    if not chunks:
        raise HTTPException(status_code=400, detail="没有切分出任何文本块")

    try:
        vectors = await embed_texts([c["text"] for c in chunks])
        store = VectorStore(chunks, np.asarray(vectors, dtype="float32"))
    except Exception as exc:  # noqa: BLE001
        logger.exception("index failed")
        raise HTTPException(status_code=502, detail=f"建索引失败：{exc}") from exc

    faiss_path, chunks_path = _index_paths(doc_id)
    store.save(faiss_path, chunks_path)
    (INDEX_DIR / f"{_safe_doc_id(doc_id)}.txt").write_text(
        "\n\n".join(text for _, text in pages), encoding="utf-8"
    )
    return {"doc_id": doc_id, "pages": len(pages), "chunks": len(chunks), "chunk_size": settings.chunk_size, "overlap": settings.chunk_overlap}


@app.post("/chat")
async def chat(req: ChatRequest, request: Request):
    _load_store(req.doc_id)
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")
    session_id = req.session_id or uuid.uuid4().hex
    key = cache_key(req.doc_id, question)

    cached = await cache.get_json(key)
    if cached and cached.get("answer"):
        return StreamingResponse(
            _stream_cached(session_id, question, cached),
            media_type="text/event-stream",
            headers=_sse_headers(),
        )

    try:
        store = _load_store(req.doc_id)
        results = await retrieve(store, question)
    except Exception as exc:  # noqa: BLE001
        logger.exception("retrieval failed")
        raise HTTPException(status_code=502, detail=f"检索失败：{exc}") from exc

    if not results:
        return StreamingResponse(
            _stream_refusal(session_id, question),
            media_type="text/event-stream",
            headers=_sse_headers(),
        )

    citations = citations_from_results(results)
    messages = build_messages(question, [r["chunk"] for r in results])
    return StreamingResponse(
        _stream_answer(request, session_id, question, messages, citations, key),
        media_type="text/event-stream",
        headers=_sse_headers(),
    )


async def _stream_cached(session_id: str, question: str, cached: dict):
    add_message(session_id, "user", question)
    yield sse({"type": "session", "session_id": session_id})
    yield sse({"type": "token", "content": cached["answer"], "cached": True})
    yield sse({"type": "citations", "items": cached.get("citations", [])})
    add_message(session_id, "assistant", cached["answer"])
    yield sse({"type": "done"})


async def _stream_refusal(session_id: str, question: str):
    add_message(session_id, "user", question)
    yield sse({"type": "session", "session_id": session_id})
    answer = "根据当前文档，没有检索到能够回答这个问题的内容。请换一种问法，或确认文档是否包含了相关信息。"
    yield sse({"type": "token", "content": answer})
    yield sse({"type": "citations", "items": []})
    add_message(session_id, "assistant", answer)
    yield sse({"type": "done"})


async def _stream_answer(request: Request, session_id: str, question: str, messages: list[dict],
                        citations: list[dict], key: str):
    add_message(session_id, "user", question)
    yield sse({"type": "session", "session_id": session_id})
    parts: list[str] = []
    disconnected = False
    try:
        async for token in stream_chat(messages):
            if await request.is_disconnected():
                disconnected = True
                break
            parts.append(token)
            yield sse({"type": "token", "content": token})
        answer = "".join(parts).strip()
        if not answer:
            answer = "模型没有返回内容，请稍后重试。"
            yield sse({"type": "token", "content": answer})
        yield sse({"type": "citations", "items": citations})
        if not disconnected:
            add_message(session_id, "assistant", answer)
            await cache.set_json(key, {"answer": answer, "citations": citations})
        yield sse({"type": "done"})
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("generation failed")
        yield sse({"type": "error", "message": "生成失败，请稍后重试"})


@app.get("/history/{session_id}")
async def history(session_id: str):
    return {"session_id": session_id, "messages": get_history(session_id)}
