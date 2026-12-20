# -*- coding: utf-8 -*-
"""端到端客户端：上传 PDF → 建索引 → 流式问答。

用法（先启动服务）：
    python scripts/client_demo.py --file sample.pdf --question "文档讲了什么？"
    python scripts/client_demo.py --doc-id <doc_id> --question "继续问"
"""

import argparse
import json
import sys
from pathlib import Path

import httpx

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--file", help="PDF 路径；首次使用时提供")
    parser.add_argument("--doc-id", help="已上传文档的 doc_id")
    parser.add_argument("--question", required=True)
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--no-index", action="store_true", help="已有索引时跳过建索引")
    args = parser.parse_args()

    doc_id = args.doc_id
    if not doc_id:
        if not args.file:
            raise SystemExit("请提供 --file 或 --doc-id")
        path = Path(args.file)
        with path.open("rb") as f:
            resp = httpx.post(
                f"{args.base_url}/documents",
                files={"file": (path.name, f, "application/pdf")},
                timeout=120,
            )
        resp.raise_for_status()
        meta = resp.json()
        doc_id = meta["doc_id"]
        print("uploaded:", meta)

    if not args.no_index:
        resp = httpx.post(f"{args.base_url}/documents/{doc_id}/index", timeout=600)
        resp.raise_for_status()
        print("indexed:", resp.json())

    payload = {"doc_id": doc_id, "question": args.question}
    if args.session_id:
        payload["session_id"] = args.session_id

    with httpx.stream("POST", f"{args.base_url}/chat", json=payload, timeout=300) as resp:
        resp.raise_for_status()
        print("\nanswer: ", end="", flush=True)
        for line in resp.iter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            etype = event.get("type")
            if etype == "token":
                if event.get("cached"):
                    print("\n[cache hit] ", end="", flush=True)
                print(event.get("content", ""), end="", flush=True)
            elif etype == "citations":
                print("\n\ncitations:")
                for item in event.get("items", []):
                    print(f"  [{item['index']}] p.{item.get('page')} (score {item.get('score')}) {item.get('snippet', '')[:80]}")
            elif etype == "error":
                print("\nerror:", event.get("message"))
            elif etype == "session":
                print(f"\nsession_id: {event.get('session_id')}\n", end="")
        print()


if __name__ == "__main__":
    main()
