# -*- coding: utf-8 -*-
"""批量跑 30 条测试问题，生成 eval/results.csv 供人工评分。

用法（先启动 FastAPI 服务并完成建索引）：
    python scripts/run_eval.py --doc-id <doc_id> --questions eval/questions.json
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import httpx

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass


def ask(base_url: str, doc_id: str, question: str) -> tuple[str, list[int]]:
    payload = {"doc_id": doc_id, "question": question}
    answer_parts: list[str] = []
    pages: list[int] = []
    with httpx.stream("POST", f"{base_url}/chat", json=payload, timeout=300) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            if event.get("type") == "token":
                answer_parts.append(event.get("content", ""))
            elif event.get("type") == "citations":
                pages = [int(item.get("page") or 0) for item in event.get("items", [])]
            elif event.get("type") == "error":
                raise RuntimeError(event.get("message", "unknown error"))
    return "".join(answer_parts).strip(), pages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--doc-id", required=True)
    parser.add_argument("--questions", default="eval/questions.json")
    parser.add_argument("--out", default="eval/results.csv")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    q_path = Path(args.questions)
    questions = json.loads(q_path.read_text(encoding="utf-8"))
    if isinstance(questions, dict):
        questions = questions.get("questions", [])
    if args.limit:
        questions = questions[: args.limit]

    rows = []
    for i, item in enumerate(questions, start=1):
        q = item["question"] if isinstance(item, dict) else str(item)
        reference = item.get("reference", "") if isinstance(item, dict) else ""
        print(f"[{i}/{len(questions)}] {q}")
        try:
            answer, pages = ask(args.base_url, args.doc_id, q)
            print("  ok, citations pages:", pages)
        except Exception as exc:  # noqa: BLE001
            answer, pages = "", []
            print("  FAILED:", exc)
        rows.append(
            {
                "question": q,
                "reference": reference,
                "answer": answer,
                "citation_pages": ",".join(str(p) for p in pages),
                "score": "",          # 人工填：正确 / 部分正确 / 错误
                "failure_reason": "", # 人工填：检索失败/模型忽略资料/引用错误...
            }
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "reference", "answer", "citation_pages", "score", "failure_reason"])
        writer.writeheader()
        writer.writerows(rows)
    print("saved:", out)


if __name__ == "__main__":
    main()
