"""
Playwright E2E Browser QA Toolset (Anthropic 'Playwright Evaluator' Pattern).

- When `playwright` is installed, drives real headless Chromium to navigate, click, fill forms,
  capture uncaught `pageerror` / `console.error` events, inspect rendered DOM text, and save
  visual screenshots to `.harness/screenshots/`.
- When `playwright` is not installed, gracefully falls back to an HTTP + structured HTML DOM
  inspector (extracting title, headings, interactive controls, forms, links) while reporting
  how to enable full Chromium rendering (`pip install playwright && playwright install chromium`).
"""

from __future__ import annotations

from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import httpx

from harness.tools.base import ToolRegistry


class _DOMSummaryParser(HTMLParser):
    """Lightweight fallback DOM analyzer extracting interactive landmarks."""

    def __init__(self) -> None:
        super().__init__()
        self.in_title = False
        self.title = ""
        self.headings: list[str] = []
        self._current_heading: list[str] | None = None
        self.buttons: int = 0
        self.inputs: list[str] = []
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "title":
            self.in_title = True
        elif tag in ("h1", "h2", "h3"):
            self._current_heading = []
        elif tag == "button":
            self.buttons += 1
        elif tag == "input":
            self.inputs.append(f"input[name={attr_map.get('name') or attr_map.get('id') or '?'}]")
        elif tag == "a" and attr_map.get("href"):
            self.links.append(str(attr_map["href"]))

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self.in_title = False
        elif tag in ("h1", "h2", "h3") and self._current_heading is not None:
            text = "".join(self._current_heading).strip()
            if text:
                self.headings.append(f"<{tag}> {text}")
            self._current_heading = None

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title += data.strip()
        if self._current_heading is not None:
            self._current_heading.append(data)


async def inspect_web_ui(
    url: str,
    screenshots_dir: Path,
    actions: list[dict[str, Any]] | None = None,
    take_screenshot: bool = True,
) -> str:
    """
    Inspect and interact with a live web page via Playwright headless Chromium (or DOM fallback).
    Actions supported: [{"type": "click", "selector": "..."}, {"type": "fill", "selector": "...", "value": "..."}, {"type": "wait", "ms": 500}]
    """
    try:
        from playwright.async_api import async_playwright  # type: ignore[import-not-found]
    except ImportError:
        return await _fallback_dom_inspect(url)

    console_errors: list[str] = []
    page_errors: list[str] = []
    action_logs: list[str] = []

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        page = await browser.new_page(viewport={"width": 1280, "height": 800})
        page.on(
            "console",
            lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
        )
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        resp = await page.goto(url, wait_until="networkidle", timeout=20_000)
        status = resp.status if resp else 0

        for step in actions or []:
            stype = step.get("type")
            sel = str(step.get("selector") or "")
            if stype == "click" and sel:
                await page.click(sel, timeout=5000)
                action_logs.append(f"clicked '{sel}'")
            elif stype == "fill" and sel:
                await page.fill(sel, str(step.get("value") or ""), timeout=5000)
                action_logs.append(f"filled '{sel}'")
            elif stype == "wait":
                await page.wait_for_timeout(int(step.get("ms") or 500))

        title = await page.title()
        visible_text = (await page.inner_text("body"))[:3000] if await page.locator("body").count() else ""

        screenshot_note = "disabled"
        if take_screenshot:
            screenshots_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            shot_path = screenshots_dir / f"qa_{ts}.png"
            await page.screenshot(path=str(shot_path), full_page=True)
            screenshot_note = str(shot_path)

        await browser.close()

    return (
        f"[Playwright Chromium E2E Audit | HTTP {status} | url={url}]\n"
        f"Title: {title}\n"
        f"Actions Executed: {', '.join(action_logs) or 'none'}\n"
        f"Console Errors ({len(console_errors)}): {console_errors or 'NONE'}\n"
        f"Uncaught Page Errors ({len(page_errors)}): {page_errors or 'NONE'}\n"
        f"Screenshot: {screenshot_note}\n"
        f"Visible Text Snapshot:\n{visible_text}"
    )


async def _fallback_dom_inspect(url: str) -> str:
    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        resp = await client.get(url)
    parser = _DOMSummaryParser()
    parser.feed(resp.text)
    return (
        f"[HTML DOM Audit (Playwright not installed — fallback mode) | HTTP {resp.status_code} | url={url}]\n"
        f"Title: {parser.title or '(none)'}\n"
        f"Headings: {parser.headings[:15]}\n"
        f"Interactive Controls: buttons={parser.buttons}, inputs={parser.inputs[:15]}\n"
        f"Links: {parser.links[:15]}\n"
        f"Raw Snippet:\n{resp.text[:2000]}"
    )


def register_browser_qa_tools(registry: ToolRegistry, screenshots_dir: Path) -> None:
    """Register browser_e2e_audit tool for UI & end-to-end interactive verification."""

    async def _browser_audit(args: dict[str, Any]) -> str:
        return await inspect_web_ui(
            url=str(args["url"]),
            screenshots_dir=screenshots_dir,
            actions=args.get("actions"),
            take_screenshot=bool(args.get("take_screenshot", True)),
        )

    registry.register(
        name="browser_e2e_audit",
        description=(
            "Navigate to a live web application URL using headless Chromium (Playwright), "
            "optionally execute interactive user actions (click, fill, wait), capture any JS console/page "
            "errors, save a screenshot, and inspect rendered visible DOM text."
        ),
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Live application URL, e.g. http://127.0.0.1:5173"},
                "actions": {
                    "type": "array",
                    "description": "Optional user steps: [{'type': 'fill', 'selector': '#todo', 'value': 'Buy milk'}, {'type': 'click', 'selector': 'button[type=submit]'}]",
                    "items": {"type": "object"},
                },
                "take_screenshot": {"type": "boolean", "description": "Save PNG screenshot to .harness/screenshots/"},
            },
            "required": ["url"],
        },
        handler=_browser_audit,
    )
