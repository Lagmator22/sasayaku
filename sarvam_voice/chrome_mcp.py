"""Multi-tab Google Chrome automation MCP server ("Claude in Chrome" style).

Uses Playwright + Chrome DevTools Protocol (CDP):
- Attaches to a live Chrome window if CHROME_CDP_URL (default http://127.0.0.1:9222)
  is listening, or launches Google Chrome with a persistent profile.
- Numbers every visible interactive element ([0], [1], ...) so both Sarvam-105B
  and local Sarvam-30B can inspect, fill forms, select dropdowns, and click
  reliably across multiple concurrent tabs.
- Dedicated browser worker thread makes multi-agent parallel tab access safe.
- Built-in safety guardrail pauses before clicking payment/submit/delete buttons
  until the user confirms by voice (`confirm_submit=True`).
- Runs as an isolated MCP server (`python -m sarvam_voice.chrome_mcp`) that
  NEVER receives `SARVAM_API_KEY`.
"""
from __future__ import annotations

import os
import queue
import re
import threading
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from sarvam_voice.ledger import ROOT

PROFILE_DIR = ROOT / ".chrome_profile"
DEFAULT_CDP = os.environ.get("CHROME_CDP_URL", "http://127.0.0.1:9222")

SENSITIVE_FIELD = re.compile(
    r"password|passcode|otp|cvv|cvc|card.?num|pin|aadhaar|pan.?num|secret", re.I
)
RISKY_ACTION = re.compile(
    r"\b(pay|payment|checkout|purchase|buy now|place order|transfer|send money|"
    r"delete|remove account|submit application|final submit|confirm payment)\b", re.I
)

# Tags every visible interactive element with `data-sasayaku-id` and returns a
# compact summary for the LLM (inspired by browser-use / Playwright MCP).
INSPECT_JS = """
() => {
  const sel = 'a[href], button, input, textarea, select, [role="button"], [role="link"], [role="textbox"], [contenteditable="true"]';
  const nodes = Array.from(document.querySelectorAll(sel));
  const items = [];
  let idx = 0;
  for (const el of nodes) {
    const rect = el.getBoundingClientRect();
    const style = window.getComputedStyle(el);
    if (rect.width < 2 || rect.height < 2 || style.visibility === 'hidden' || style.display === 'none') continue;
    if (el.disabled) continue;
    el.setAttribute('data-sasayaku-id', String(idx));
    let label = '';
    if (el.id) {
      const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
      if (lbl) label = lbl.innerText.trim();
    }
    if (!label && el.closest('label')) {
      label = el.closest('label').innerText.trim().split('\\n')[0];
    }
    if (!label) label = el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.getAttribute('name') || '';
    const tag = el.tagName.toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    const text = (el.innerText || el.value || '').trim().slice(0, 80);
    let options = [];
    if (tag === 'select') {
      options = Array.from(el.options).slice(0, 12).map(o => o.text.trim());
    }
    items.push({
      id: idx,
      tag,
      type,
      label: label.slice(0, 80),
      name: (el.getAttribute('name') || '').slice(0, 60),
      placeholder: (el.getAttribute('placeholder') || '').slice(0, 80),
      text,
      value: type === 'password' ? '***' : (el.value || '').toString().slice(0, 80),
      options,
    });
    idx += 1;
    if (idx >= 80) break;
  }
  const bodyText = (document.body ? document.body.innerText : '').replace(/\\s+/g, ' ').trim().slice(0, 2200);
  return { title: document.title || '', url: location.href, elements: items, text: bodyText };
}
"""

mcp = FastMCP("chrome")


class ChromeController:
    """Thread-safe multi-tab Playwright/Chrome controller on a single worker thread."""

    def __init__(self, cdp_url: str | None = None, headless: bool | None = None,
                 profile_dir: Path | None = None):
        self.cdp_url = cdp_url if cdp_url is not None else os.environ.get("CHROME_CDP_URL", DEFAULT_CDP)
        self.headless = (
            headless if headless is not None
            else os.environ.get("CHROME_HEADLESS", "0") == "1"
        )
        self.profile_dir = Path(profile_dir or PROFILE_DIR)
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._pw = None
        self._browser = None
        self._context = None
        self._tabs: dict[str, Any] = {}
        self._next_id = 1
        self._attached_cdp = False

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._worker_loop, daemon=True, name="sasayaku-chrome"
            )
            self._thread.start()

    def _worker_loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._teardown()
                return
            fn, fut = item
            try:
                fut.set_result(fn())
            except BaseException as exc:
                fut.set_exception(exc)

    def _call(self, fn):
        self._ensure_thread()
        fut: Future = Future()
        self._q.put((fn, fut))
        return fut.result(timeout=60)

    def _ensure_context(self):
        if self._context is not None:
            return self._context
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        # 1. Try attaching to user's live Chrome over CDP first
        if self.cdp_url and not self.headless:
            try:
                self._browser = self._pw.chromium.connect_over_cdp(self.cdp_url, timeout=1500)
                self._context = (
                    self._browser.contexts[0]
                    if self._browser.contexts
                    else self._browser.new_context()
                )
                self._attached_cdp = True
                for page in self._context.pages:
                    self._register_page(page)
                return self._context
            except Exception:
                pass
        # 2. Launch Chrome cleanly (uses installed Google Chrome on macOS/Windows)
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        launch_kw: dict[str, Any] = {
            "user_data_dir": str(self.profile_dir),
            "headless": self.headless,
            "viewport": {"width": 1280, "height": 840},
        }
        try:
            self._context = self._pw.chromium.launch_persistent_context(
                channel="chrome", **launch_kw
            )
        except Exception:
            self._context = self._pw.chromium.launch_persistent_context(**launch_kw)
        for page in self._context.pages:
            self._register_page(page)
        return self._context

    def _register_page(self, page) -> str:
        for tid, existing in list(self._tabs.items()):
            if existing is page:
                return tid
        tid = f"t{self._next_id}"
        self._next_id += 1
        self._tabs[tid] = page
        return tid

    def _get_page(self, tab_id: str):
        ctx = self._ensure_context()
        # Drop closed pages
        for tid in list(self._tabs):
            try:
                if self._tabs[tid].is_closed():
                    del self._tabs[tid]
            except Exception:
                del self._tabs[tid]
        if tab_id in self._tabs:
            return self._tabs[tab_id]
        if not tab_id and self._tabs:
            return next(iter(self._tabs.values()))
        if not self._tabs and ctx.pages:
            tid = self._register_page(ctx.pages[0])
            return self._tabs[tid]
        raise ValueError(f"Tab '{tab_id}' not found. Open tabs: {list(self._tabs)}")

    def list_tabs(self) -> list[dict]:
        def _do():
            ctx = self._ensure_context()
            for p in ctx.pages:
                if not p.is_closed():
                    self._register_page(p)
            out = []
            for tid, p in list(self._tabs.items()):
                if p.is_closed():
                    del self._tabs[tid]
                    continue
                out.append({"tab_id": tid, "title": p.title(), "url": p.url})
            return out
        return self._call(_do)

    def open_tab(self, url: str) -> dict:
        def _do():
            ctx = self._ensure_context()
            page = ctx.new_page()
            tid = self._register_page(page)
            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            info = page.evaluate(INSPECT_JS)
            return {"tab_id": tid, "title": info["title"], "url": info["url"],
                    "elements_count": len(info["elements"]),
                    "preview": info["text"][:400]}
        return self._call(_do)

    def navigate(self, tab_id: str, url: str) -> dict:
        def _do():
            page = self._get_page(tab_id)
            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            info = page.evaluate(INSPECT_JS)
            return {"tab_id": tab_id, "title": info["title"], "url": info["url"],
                    "elements_count": len(info["elements"])}
        return self._call(_do)

    def inspect(self, tab_id: str) -> dict:
        def _do():
            page = self._get_page(tab_id)
            return {"tab_id": tab_id, **page.evaluate(INSPECT_JS)}
        return self._call(_do)

    def fill_form(self, tab_id: str, fields: dict[str, str]) -> dict:
        """Fill multiple fields by element index ('0') or label/name/placeholder match."""
        def _do():
            page = self._get_page(tab_id)
            snap = page.evaluate(INSPECT_JS)
            elements = snap["elements"]
            filled, skipped, missing = [], [], []
            for key, value in fields.items():
                key_s = str(key).strip()
                target = None
                if key_s.isdecimal():
                    eid = int(key_s)
                    target = next((e for e in elements if e["id"] == eid), None)
                if target is None:
                    low = key_s.lower()
                    for e in elements:
                        hay = f"{e['label']} {e['name']} {e['placeholder']}".lower()
                        if low in hay and e["tag"] in ("input", "textarea", "select"):
                            target = e
                            break
                if target is None:
                    missing.append(key_s)
                    continue
                ident = f"{target['type']} {target['label']} {target['name']} {target['placeholder']}"
                if target["type"] == "password" or SENSITIVE_FIELD.search(ident):
                    skipped.append(f"{key_s} (sensitive field — enter manually)")
                    continue
                loc = page.locator(f'[data-sasayaku-id="{target["id"]}"]').first
                if target["tag"] == "select":
                    try:
                        loc.select_option(label=str(value))
                    except Exception:
                        loc.select_option(value=str(value))
                elif target["type"] in ("checkbox", "radio"):
                    if str(value).lower() in ("true", "1", "yes", "on", "check"):
                        loc.check()
                    else:
                        loc.uncheck()
                else:
                    loc.fill(str(value))
                filled.append(f"[{target['id']}] {target['label'] or target['name'] or key_s} = {value}")
            return {"tab_id": tab_id, "filled": filled, "skipped": skipped, "missing": missing}
        return self._call(_do)

    def click(self, tab_id: str, element_id: int, confirm_submit: bool = False) -> dict:
        def _do():
            page = self._get_page(tab_id)
            snap = page.evaluate(INSPECT_JS)
            target = next((e for e in snap["elements"] if e["id"] == int(element_id)), None)
            if target is None:
                return {"ok": False, "error": f"Element [{element_id}] not found. Run chrome_inspect first."}
            desc = f"{target['tag']} {target['type']} {target['label']} {target['text']}".strip()
            if not confirm_submit and (target["type"] == "submit" or RISKY_ACTION.search(desc)):
                return {
                    "ok": False,
                    "needs_confirmation": True,
                    "message": (
                        f"SAFETY CHECK: About to click [{element_id}] '{target['text'] or target['label']}'. "
                        f"Ask the user to confirm by voice before calling chrome_click with confirm_submit=True."
                    ),
                }
            loc = page.locator(f'[data-sasayaku-id="{int(element_id)}"]').first
            loc.click(timeout=10000)
            page.wait_for_timeout(300)
            return {"ok": True, "tab_id": tab_id, "clicked": desc,
                    "url": page.url, "title": page.title()}
        return self._call(_do)

    def select(self, tab_id: str, element_id: int, value: str) -> dict:
        def _do():
            page = self._get_page(tab_id)
            loc = page.locator(f'[data-sasayaku-id="{int(element_id)}"]').first
            try:
                loc.select_option(label=value)
            except Exception:
                loc.select_option(value=value)
            return {"ok": True, "tab_id": tab_id, "element_id": element_id, "selected": value}
        return self._call(_do)

    def scroll(self, tab_id: str, direction: str = "down", pixels: int = 600) -> dict:
        def _do():
            page = self._get_page(tab_id)
            delta = pixels if direction != "up" else -pixels
            page.mouse.wheel(0, delta)
            return {"ok": True, "tab_id": tab_id, "scrolled": delta}
        return self._call(_do)

    def press_key(self, tab_id: str, key: str) -> dict:
        def _do():
            page = self._get_page(tab_id)
            page.keyboard.press(key)
            return {"ok": True, "tab_id": tab_id, "key": key}
        return self._call(_do)

    def close_tab(self, tab_id: str) -> dict:
        def _do():
            page = self._tabs.pop(tab_id, None)
            if page is None:
                return {"ok": False, "error": f"No tab {tab_id}"}
            if not page.is_closed():
                page.close()
            return {"ok": True, "closed": tab_id}
        return self._call(_do)

    def _teardown(self) -> None:
        try:
            if self._attached_cdp and self._browser is not None:
                self._browser.close()
            elif self._context is not None:
                self._context.close()
        except Exception:
            pass
        try:
            if self._pw is not None:
                self._pw.stop()
        except Exception:
            pass
        self._tabs.clear()
        self._context = self._browser = self._pw = None

    def close(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._q.put(None)
            self._thread.join(timeout=10)


_controller = ChromeController()


def format_inspect(snap: dict) -> str:
    lines = [f"Tab {snap['tab_id']}: {snap['title']} ({snap['url']})", "", "Interactive elements:"]
    for e in snap["elements"]:
        opts = f" options={e['options']}" if e["options"] else ""
        val = f" value={e['value']!r}" if e["value"] else ""
        lbl = e["label"] or e["text"] or e["name"] or e["placeholder"]
        lines.append(f"  [{e['id']}] <{e['tag']}{' ' + e['type'] if e['type'] else ''}> {lbl}{val}{opts}")
    if snap["text"]:
        lines.extend(["", "Visible text:", snap["text"][:1400]])
    return "\n".join(lines)


@mcp.tool
def chrome_list_tabs() -> str:
    """List all open Chrome tabs with their tab_id, title, and URL."""
    tabs = _controller.list_tabs()
    if not tabs:
        return "No tabs open yet. Call chrome_open_tab(url)."
    return "\n".join(f"[{t['tab_id']}] {t['title']} — {t['url']}" for t in tabs)


@mcp.tool
def chrome_open_tab(url: str) -> str:
    """Open a URL in a new Chrome tab and return its tab_id and summary."""
    info = _controller.open_tab(url)
    return (
        f"Opened tab {info['tab_id']}: {info['title']} ({info['url']}). "
        f"{info['elements_count']} interactive elements. Call chrome_inspect('{info['tab_id']}') to see fields."
    )


@mcp.tool
def chrome_navigate(tab_id: str, url: str) -> str:
    """Navigate an existing Chrome tab to a new URL."""
    info = _controller.navigate(tab_id, url)
    return f"Tab {info['tab_id']} navigated to {info['title']} ({info['url']})."


@mcp.tool
def chrome_inspect(tab_id: str) -> str:
    """Inspect a Chrome tab: returns numbered interactive elements ([0], [1], ...) and page text."""
    return format_inspect(_controller.inspect(tab_id))


@mcp.tool
def chrome_fill_form(tab_id: str, fields: dict[str, str]) -> str:
    """Fill one or more form fields on a Chrome tab. Keys can be element index ('0')
    or field label/name/placeholder (e.g. {'Full Name': 'Ananya', 'Email': 'a@b.com'}).
    Automatically skips password/OTP/card fields for safety."""
    res = _controller.fill_form(tab_id, fields)
    parts = []
    if res["filled"]:
        parts.append("Filled: " + "; ".join(res["filled"]))
    if res["skipped"]:
        parts.append("Skipped for safety: " + "; ".join(res["skipped"]))
    if res["missing"]:
        parts.append("Not found: " + ", ".join(res["missing"]))
    return "\n".join(parts) or "No fields changed."


@mcp.tool
def chrome_click(tab_id: str, element_id: int, confirm_submit: bool = False) -> str:
    """Click an interactive element by its [id] from chrome_inspect.
    For payment/submit/delete buttons, pauses for user voice confirmation unless confirm_submit=True."""
    res = _controller.click(tab_id, element_id, confirm_submit=confirm_submit)
    if res.get("needs_confirmation"):
        return res["message"]
    if not res.get("ok"):
        return f"Error: {res.get('error')}"
    return f"Clicked {res['clicked']} on tab {tab_id}. Now at {res['title']} ({res['url']})."


@mcp.tool
def chrome_select(tab_id: str, element_id: int, value: str) -> str:
    """Choose an option from a <select> dropdown by its [id]."""
    res = _controller.select(tab_id, element_id, value)
    return f"Selected {res['selected']!r} on element [{element_id}] in tab {tab_id}."


@mcp.tool
def chrome_scroll(tab_id: str, direction: str = "down") -> str:
    """Scroll a Chrome tab 'down' or 'up'."""
    _controller.scroll(tab_id, direction=direction)
    return f"Scrolled {direction} on tab {tab_id}."


@mcp.tool
def chrome_close_tab(tab_id: str) -> str:
    """Close a Chrome tab by tab_id."""
    res = _controller.close_tab(tab_id)
    return f"Closed tab {tab_id}." if res.get("ok") else f"Error: {res.get('error')}"


if __name__ == "__main__":
    mcp.run(show_banner=False)
