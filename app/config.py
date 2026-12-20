# -*- coding: utf-8 -*-
"""集中读取环境变量，避免在代码里硬编码 API Key。"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # 对话模型（OpenAI 兼容接口）
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.siliconflow.cn/v1")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")

    # Embedding 模型（OpenAI 兼容接口，可以和对话模型用不同服务商）
    embedding_base_url: str = os.getenv("EMBEDDING_BASE_URL", "https://api.siliconflow.cn/v1")
    embedding_api_key: str = os.getenv("EMBEDDING_API_KEY", "")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

    # RAG 参数
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "50"))
    top_k: int = int(os.getenv("TOP_K", "4"))

    # Redis 缓存（不可用时自动退回进程内缓存）
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    redis_ttl: int = int(os.getenv("REDIS_TTL", "3600"))

    # 请求与重试
    max_retries: int = int(os.getenv("MAX_RETRIES", "2"))
    request_timeout: float = float(os.getenv("REQUEST_TIMEOUT", "60"))

    data_dir: Path = Path(os.getenv("DATA_DIR", "data"))


settings = Settings()
