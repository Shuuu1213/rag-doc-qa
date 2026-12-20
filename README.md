# RAG 文档问答助手（FastAPI + FAISS + DeepSeek + BGE-M3）

一个可运行的 RAG 系统：上传 PDF → 文本抽取与切分 → Embedding → FAISS 检索 → 大模型生成 → FastAPI + SSE 流式返回 → Redis 缓存 → 历史记录。

仓库附带一份 **8 页虚构示例文档**、**30 条评测问题与结果**，以及一个快速演示视频：

![界面截图](docs/demo_screenshot.png)

- **演示视频（约 52 秒，无音轨）**：[docs/demo.webm](docs/demo.webm)
- **演示脚本 / 配音稿**：[docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md)

**当前示例结果**：30 条测试（15 条事实 + 10 条跨段落 + 5 条拒答）**30/30 正确**；整篇上下文平均值 6319.6 tokens，RAG 检索片段平均值 1870.5 tokens，**平均降低 70.4%**（使用 `cl100k_base` 近似 tokenizer，不含输出 token）。这是自建小样本结果，不能代表通用复杂文档上的效果。

## 1. 最终你会得到什么

- `POST /documents`：上传 PDF，返回 `doc_id`
- `POST /documents/{doc_id}/index`：切分、向量化、建索引
- `POST /chat`：检索 top-k 片段 → 调大模型 → SSE 流式返回 → 附带引用片段
- `GET /history/{session_id}`：查看会话历史
- `GET /`：浏览器界面（上传 PDF、建索引、流式问答）
- `GET /health`：健康检查
- Redis 缓存高频问题；Redis 不可用时退回进程内缓存
- 超时/限流重试；错误用 SSE `error` 事件返回
- Docker / docker-compose
- 评测辅助：30 条问题的组织方式；`measure_tokens.py` 统计“整篇上下文 vs 检索片段”的 prompt token 差异

## 2. 架构

```mermaid
flowchart LR
    A[上传 PDF] --> B[抽取文本]
    B --> C[切分 chunk]
    C --> D[Embedding API]
    D --> E[FAISS 索引]
    F[用户问题] --> G[查询 Embedding]
    G --> H[检索 top-k]
    E --> H
    H --> I[拼接 Prompt]
    I --> J[大模型 API]
    J --> K[SSE 流式 token]
    H --> L[引用片段]
    C --> M[chunk 元数据/页码]
```

核心目录：

```text
rag_demo/
├─ app/
│  ├─ main.py           # FastAPI 入口与 4 个核心接口
│  ├─ pdf_utils.py      # PDF 抽取、切分
│  ├─ rag.py            # Prompt、检索、SSE 工具
│  ├─ vector_store.py   # FAISS 索引
│  ├─ embeddings.py     # Embedding API 封装
│  ├─ llm.py            # 对话 API、流式输出、重试
│  ├─ cache.py          # Redis / 内存缓存
│  ├─ history.py        # SQLite 会话历史
│  └─ config.py         # 环境变量
├─ scripts/
│  ├─ check_env.py      # 检查 API 连通性
│  ├─ client_demo.py    # 端到端上传 + 流式问答
│  └─ measure_tokens.py # token 对比
├─ tests/test_core.py   # 不依赖 API 的离线测试
├─ eval/                # 30 条测试问题的格式与说明
├─ data/                # 运行时生成（不要提交）
├─ requirements.txt
├─ .env.example
├─ Dockerfile
└─ docker-compose.yml
```

## 3. 环境准备

要求：Python 3.10+（建议 3.11）、电脑可访问外网、一个大模型 API Key。

```powershell
cd rag_demo
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如果 PowerShell 允许激活，也可以：

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 4. 配置 API

复制并填写环境变量：

```powershell
Copy-Item .env.example .env
notepad .env
```

需要一个**对话模型**和一个**Embedding 模型**。二者是不同接口，可以来自不同服务商。示例配置（以服务商当前文档为准）：

```dotenv
LLM_BASE_URL=https://api.siliconflow.cn/v1
LLM_API_KEY=你的key
LLM_MODEL=Qwen/Qwen2.5-7B-Instruct

EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_API_KEY=你的key
EMBEDDING_MODEL=BAAI/bge-m3
```

- 如果你用 DeepSeek 做对话：`LLM_BASE_URL=https://api.deepseek.com/v1`、`LLM_MODEL=deepseek-chat`；但 DeepSeek 不提供 Embedding，Embedding 仍需另一家服务。
- 如果你用阿里云百炼、其他 OpenAI 兼容服务，按它的 base URL / model 填即可。
- **不要把 `.env` 提交到 GitHub**；`.gitignore` 已忽略它。

检查接口：

```powershell
.\.venv\Scripts\python.exe scripts\check_env.py
```

正常会打印 Embedding 维度（例如 1024）和一句模型回答。报错先解决这里，再做后面。

## 5. 跑离线测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

这是验证切分与 FAISS 检索逻辑，不调用 API。通过后再起服务。

## 6. 启动服务

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

也可以直接双击 `start.bat`（自动进入脚本目录并启动服务）；`check_env.bat` 用于检查 API 配置。

打开浏览器访问 `http://127.0.0.1:8000`，可以直接在网页里上传 PDF、建索引、流式提问；访问 `http://127.0.0.1:8000/docs` 可以看到接口交互文档。也可以直接使用客户端脚本。

准备一个**可复制文字的 PDF**（不是扫描图片）。例如你课程里的一份讲稿、论文、产品说明，建议 5–20 页。仓库自带 **`sample_public.pdf`**（8 页，虚构示例，可公开上传 GitHub）可以用于演示；`sample.pdf` 是 2 页的快速验证版。

```powershell
.\.venv\Scripts\python.exe scripts\client_demo.py --file "D:\path\your.pdf" --question "这份文档主要讲了什么？"
```

脚本会依次完成：上传 → 建索引 → 流式提问。输出类似：

```text
uploaded: {'doc_id': '...', 'filename': 'your.pdf', 'size': 123456}
indexed: {'doc_id': '...', 'pages': 12, 'chunks': 85, 'chunk_size': 500, 'overlap': 50}
session_id: ...

answer: ... [1] ...
citations:
  [1] p.3 (score 0.61) ...
```

记下 `doc_id`，后续可以继续问：

```powershell
.\.venv\Scripts\python.exe scripts\client_demo.py --doc-id <doc_id> --question "作者用了哪些方法？" --no-index
```

客户端的 `--session-id` 可以跨请求延续同一个会话历史。

## 7. 四个接口的约定

| 接口 | 方法 | 输入 | 输出 |
| --- | --- | --- | --- |
| `/documents` | POST | `multipart/form-data`，字段 `file` | `doc_id`、文件名、大小 |
| `/documents/{doc_id}/index` | POST | 无 | 页数、chunk 数、chunk_size、overlap |
| `/chat` | POST | JSON：`doc_id`、`question`、可选 `session_id` | `text/event-stream` |
| `/history/{session_id}` | GET | 路径参数 | 消息列表 |

SSE 事件均为 `data: {...}\n\n`：

```json
{"type": "session", "session_id": "..."}
{"type": "token", "content": "检索"}
{"type": "citations", "items": [{"index": 1, "page": 3, "score": 0.61, "snippet": "..."}]}
{"type": "done"}
```

缓存命中时会多一个 `"cached": true`；错误时是 `{"type": "error", "message": "..."}`。

## 8. 启用 Redis 缓存

使用 Docker：

```powershell
docker run -d --name rag-redis -p 6379:6379 redis:7-alpine
```

或：

```powershell
docker compose up -d redis
```

没有 Docker 的 Windows 可以安装轻量版 Redis on Windows（3.0.504，足够本项目缓存验证）：

```powershell
winget install -e --id Redis.Redis
```

安装后重新打开终端，执行 `redis-cli ping`，返回 `PONG` 即说明 Redis 正在运行。如果没有运行，在另一个终端执行 `"C:\Program Files\Redis\redis-server.exe" "C:\Program Files\Redis\redis.windows.conf"`。

再启动应用，启动日志应出现 `Redis connected`。如果出现 `Redis unavailable, fallback to in-memory cache`，说明没有连上；此时代码虽然还能用内存缓存，但你就不能声称自己做了 Redis，先修好再继续。验证方式：同一个问题连续问两次，第二次在客户端脚本中会打印 `[cache hit]`（或 SSE 中出现 `"cached": true`），并在 Redis 中看到 `rag:<doc_id>:...` 键。

```powershell
.\.venv\Scripts\python.exe scripts\client_demo.py --doc-id <doc_id> --question "你问过的问题" --no-index
```

## 9. 评测：30 条测试问题

1. 选一份你熟悉的文档。
2. 造 30 条问题：**15 条单点事实 + 10 条跨段落/多跳 + 5 条文档没有提到的问题**。
3. 每条写下：问题、标准答案、依据页码。
4. 逐条调用 `/chat`，记录：模型回答、引用页码、评分（正确/部分/错误）、失败原因。
5. 不要用“感觉不错”代替正确率；你可以用 Excel 或 Markdown 表格。
6. 需要批量调用时，服务启动后运行：`python scripts/run_eval.py --doc-id <doc_id> --questions eval/questions.json`，会生成 `eval/results.csv`，你只需在 `score` 和 `failure_reason` 两列人工填写。
7. 仓库已经为 `sample_public.pdf` 准备好 30 条问题，可直接用 `eval/questions.sample_public.json`；换成自己的文档时，请按同样的 15+10+5 结构重写问题。

```powershell
Copy-Item eval\questions.template.json eval\questions.json
notepad eval\questions.json
```

`questions.json` 至少是：

```json
[
  {"question": "你的问题 1", "reference": "标准答案/Keywords"},
  {"question": "你的问题 2", "reference": "标准答案/Keywords"}
]
```

统计 token 对比：

```powershell
.\.venv\Scripts\python.exe scripts\measure_tokens.py --doc-id <doc_id> --questions eval\questions.json
```

输出“整篇上下文平均 prompt tokens / RAG 平均 prompt tokens / 平均降低百分比说明”。注意：`cl100k_base` 是近似 tokenizer，只用于相对比较；结论要写清方法。

**本仓库示例文档的实测结果**（`sample_public.pdf`，8 页、18 个 chunk）：

- 30 条测试：15 条事实、10 条跨段落、5 条不可回答，人工核对 30/30 正确；
- 整篇上下文平均 prompt tokens：6319.6；
- RAG 检索片段平均 prompt tokens：1870.5；
- 平均降低：**70.4%**。

对应文件为 `eval/questions.sample_public.json` 与 `eval/results.csv`。不同文档得到的 token 降低比例可能差异很大，请以自己的评测结果为准。

## 10. Docker 部署

```powershell
docker compose up --build
```

容器里会同时启动 `app` 和 `redis`，API 在 `http://127.0.0.1:8000`。`.env` 通过 `env_file` 注入；不要用 `COPY .env` 把密钥打进镜像。修改代码后重新 build。

## 11. 常见报错

| 报错 | 排查 |
| --- | --- |
| `LLM_API_KEY 未设置` | `.env` 没填或没在 `rag_demo` 目录下启动 |
| `401 / invalid_api_key` | key 复制错、base URL 与模型不匹配 |
| Embedding 失败 | 该服务商是否提供 embedding 接口；模型名是否可用；embedding 的 key/base URL 是否填对 |
| `PDF 中没有可提取的文本` | 扫描件，需要 OCR；换一份文字型 PDF |
| `index not found` | 先调用 `/index`，或客户端带 `--file` 重新走一遍 |
| `context length` 报错 | 文档/问题太长；减小 top-k、chunk_size，换更长上下文模型 |
| Redis 警告 | 没启动 Redis 或端口不对；用 `redis-cli ping` 检查；确认后重启应用 |
| `pip install faiss-cpu` 很慢 | Windows 需 64 位 Python 3.10–3.12；可先装其他依赖，再单独 `python -m pip install faiss-cpu`；或使用 conda 安装 |
| 回答没有引用 | 检查 Prompt 是否被模型忽略；可提高模型能力、强制结构化输出；引用事件是检索来源，不保证模型每句都标了号 |

## 12. 设计决策与常见问题

**为什么用 RAG，不微调模型？**
RAG 不修改模型参数，知识更新成本低，回答可以附带原文出处；微调更适合改变输出风格或任务格式。当前场景有 8 页可配置的文档，需求是“基于文档回答且能溯源”，因此选择 RAG。

**chunk_size 和 overlap 怎么定？**
当前配置是 `chunk_size=500`、`overlap=50`，属于经验值：500 字左右能保留一个较完整的语义段，50 字重叠减少答案被切断。没有做系统性的参数网格搜索，后续可以在验证集上对比 250/500/1000 三档。

**Embedding 和 FAISS 用的是什么？**
Embedding 是 `BAAI/bge-m3`，向量维度 1024；向量做 L2 归一化后写入 FAISS `IndexFlatIP`，内积等价于余弦相似度。当前数据规模很小，Flat 索引足够；数据量到百万级再考虑 IVF/HNSW 或独立向量数据库。

**top_k 为什么是 4？**
在召回率、噪声和 Prompt token 成本之间取折中。太大容易引入无关片段，太小可能漏召回。这个值没有做大规模调参，整体仍是可调整参数。

**30 条评测怎么构成、结果如何？**
15 条单点事实、10 条跨段落/多跳、5 条文档没有答案的问题；人工按参考答案核对，当前 30/30 正确。测试文档和问题集都是自建的小样本，结果不代表复杂真实文档上的通用效果。

**70.4% 的 token 降低是怎么算的？**
分别对 30 个问题构造两种 Prompt：整篇文档放入上下文，以及只放检索得到的 top-4 片段。使用 `cl100k_base` 统计 prompt 内容 token 并取平均值：6319.6 降到 1870.5，降低 70.4%。不包含输出 token；`cl100k_base` 是近似 tokenizer，只适合做相对比较。

**SSE 怎么实现？**
FastAPI 用 `StreamingResponse` 返回 `text/event-stream`，事件类型包括 `session`、`token`、`citations`、`done` 和 `error`。回答逐 token 推送给浏览器；客户端断开时停止生成，不把不完整内容写入缓存。

**Redis 缓存怎么设计？**
缓存完整回答和引用片段，key 为 `rag:<doc_id>:<标准化问题的 SHA1>`，默认 TTL 3600 秒。Redis 不可用时退回进程内缓存，启动日志会给出警告。文档更新后需要重建索引，缓存通过 TTL 过期。

## 13. 已知限制与后续计划

当前是一个最小可运行版本，已知限制包括：

- 按页切分，跨页答案可能被切断；可改成跨页滑窗；
- 不处理扫描件/表格结构；可加 OCR、表格解析；
- 只做向量检索，没有 BM25 / RRF / Rerank；数据量大后可加混合检索和重排；
- 没有查询改写和真正的多轮对话上下文，目前只保存历史记录；
- Redis 缓存是问题哈希 + TTL，文档更新后依赖过期；
- 单机、同步建索引；可加任务队列、异步索引和限流；
- Token 对比使用 `cl100k_base` 近似，不是服务商真实计费口径。

---

## 14. 数据与隐私

- 仓库只包含虚构示例文档 `sample_public.pdf`，不包含真实个人、医疗或业务数据；
- `.env`、`.venv/`、`data/` 运行数据已通过 `.gitignore` 排除；
- 如果要换成自己的论文或报告作为测试文档，请先删除姓名、电话、单位等个人信息，并确认你有权公开。
