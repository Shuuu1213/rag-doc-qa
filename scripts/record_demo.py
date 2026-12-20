# -*- coding: utf-8 -*-
"""用 Edge 自动录制约 1 分钟的 RAG 演示视频（无音轨，供后续配音/直接播放）。

可选依赖：
    pip install playwright
    python -m playwright install ffmpeg

运行前请先启动 start.bat，并确保 Redis 可用。
"""

import asyncio
import glob
import os
import shutil
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
VIDEO_DIR = DOCS / "_video"
PDF = ROOT / "sample_public.pdf"


async def ask(page, question, wait_ms=4000):
    await page.fill("#questionInput", question)
    await page.wait_for_timeout(700)
    await page.click("#askBtn")
    await page.wait_for_function(
        "document.getElementById('askBtn').disabled === false",
        timeout=120000,
    )
    await page.wait_for_timeout(wait_ms)


async def main() -> None:
    DOCS.mkdir(exist_ok=True)
    VIDEO_DIR.mkdir(exist_ok=True)
    for old in VIDEO_DIR.glob("*"):
        old.unlink()

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            channel="msedge",
            headless=True,
            args=["--disable-gpu", "--force-device-scale-factor=1"],
        )
        context = await browser.new_context(
            viewport={"width": 1440, "height": 900},
            record_video_dir=str(VIDEO_DIR),
            record_video_size={"width": 1440, "height": 900},
        )
        page = await context.new_page()
        await page.goto("http://127.0.0.1:8000", wait_until="networkidle")
        await page.wait_for_timeout(3000)

        await page.set_input_files("#fileInput", str(PDF))
        await page.wait_for_timeout(1500)
        await page.click("#uploadBtn")
        await page.wait_for_function(
            "document.getElementById('uploadStatus').textContent.includes('索引完成')",
            timeout=120000,
        )
        await page.wait_for_timeout(4000)

        await ask(page, "请分点介绍这份文档的主要内容和结构。", wait_ms=8000)
        await ask(page, "普通读者证单次最多可以借多少册图书？", wait_ms=4000)
        await ask(page, "普通读者证借了 8 册书，全部逾期 10 天归还，需要支付多少逾期费？", wait_ms=4000)
        await ask(page, "城市书房是否提供免费打印服务？", wait_ms=6000)

        await page.evaluate("document.querySelector('.messages').scrollTop = 0")
        await page.wait_for_timeout(1500)
        await page.screenshot(path=str(DOCS / "demo_screenshot.png"), full_page=False)
        await page.wait_for_timeout(1500)

        await context.close()
        await browser.close()

    videos = sorted(glob.glob(str(VIDEO_DIR / "*.webm")), key=os.path.getmtime)
    if not videos:
        raise SystemExit("no video produced")
    target = DOCS / "demo.webm"
    shutil.copyfile(videos[-1], target)
    print("video:", target, "bytes:", target.stat().st_size)
    print("screenshot:", DOCS / "demo_screenshot.png")


if __name__ == "__main__":
    asyncio.run(main())
