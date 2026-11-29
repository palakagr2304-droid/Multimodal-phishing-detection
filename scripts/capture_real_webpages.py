"""Capture official brand webpages for real-world evaluation screenshots.

These screenshots are kept separate from the training dataset because they
are not manually annotated with logo bounding boxes.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from playwright.async_api import async_playwright


PAGES = {
    "Google": "https://www.google.com",
    "Microsoft": "https://www.microsoft.com",
    "Okta": "https://www.okta.com",
    "PayPal": "https://www.paypal.com",
    "Amazon": "https://www.amazon.com",
    "Netflix": "https://www.netflix.com",
    "Apple": "https://www.apple.com",
}
OUTPUT = Path("data/real_webpages")


async def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, str]] = []
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        context = await browser.new_context(viewport={"width": 1440, "height": 900}, locale="en-US")
        page = await context.new_page()
        for brand, url in PAGES.items():
            output_path = OUTPUT / f"{brand.lower()}.png"
            status = "ok"
            error = ""
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=45_000)
                await page.wait_for_timeout(2_000)
                await page.screenshot(path=str(output_path), full_page=True)
            except Exception as exc:  # keep other brands running if one page blocks automation
                status = "failed"
                error = str(exc)
            manifest.append({"brand": brand, "url": url, "status": status, "error": error})
        await browser.close()
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
