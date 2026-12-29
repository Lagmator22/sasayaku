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
from urllib.parse import quote_plus, urlparse

from fastmcp import FastMCP

from sarvam_voice.ledger import ROOT
from sarvam_voice.sandbox import is_public, why_not_url

PROFILE_DIR = Path(os.environ.get("CHROME_PROFILE_DIR") or (ROOT / ".chrome_profile"))
DEFAULT_CDP = os.environ.get("CHROME_CDP_URL", "http://127.0.0.1:9222")

# Verified working search URLs for popular Indian & global sites so the agent
# never guesses broken `/search?q=...` paths (like Reliance Digital 404 or Croma 'Search null').
SITE_SEARCH_URLS: dict[str, str] = {
    "amazon": "https://www.amazon.in/s?k={q}",
    "amazon.in": "https://www.amazon.in/s?k={q}",
    "amazon.com": "https://www.amazon.com/s?k={q}",
    "flipkart": "https://www.flipkart.com/search?q={q}",
    "flipkart.com": "https://www.flipkart.com/search?q={q}",
    "croma": "https://www.croma.com/searchB?q={q}%3Arelevance&text={q}",
    "croma.com": "https://www.croma.com/searchB?q={q}%3Arelevance&text={q}",
    "reliancedigital": "https://www.reliancedigital.in/products?q={q}",
    "reliancedigital.in": "https://www.reliancedigital.in/products?q={q}",
    "reliance digital": "https://www.reliancedigital.in/products?q={q}",
    "vijaysales": "https://www.vijaysales.com/search-listing?q={q}",
    "vijaysales.com": "https://www.vijaysales.com/search-listing?q={q}",
    "1mg": "https://www.1mg.com/search/all?name={q}",
    "tata1mg": "https://www.1mg.com/search/all?name={q}",
    "pharmeasy": "https://pharmeasy.in/search/all?name={q}",
    "youtube": "https://www.youtube.com/results?search_query={q}",
    "youtube.com": "https://www.youtube.com/results?search_query={q}",
    "wikipedia": "https://en.wikipedia.org/w/index.php?search={q}",
    "wikipedia.org": "https://en.wikipedia.org/w/index.php?search={q}",
    "pubmed": "https://pubmed.ncbi.nlm.nih.gov/?term={q}",
    "scholar": "https://scholar.google.com/scholar?q={q}",
    "google": "https://www.google.com/search?q={q}",
}

ERROR_PAGE_RE = re.compile(
    r"(page (was )?not found|404\s*(error|not found)|search null|something went wrong|"
    r"we couldn'?t find that page|this page isn'?t available)",
    re.I,
)

# Dismisses common location/cookie/login modals that block Indian e-commerce sites (Croma, Flipkart, etc.)
DISMISS_POPUPS_JS = """
() => {
  const closeSelectors = [
    '[role="dialog"] button[aria-label*="close" i]',
    '[role="dialog"] button[aria-label*="dismiss" i]',
    '[class*="modal" i] button[class*="close" i]',
    '[class*="popup" i] button[class*="close" i]',
    'button[aria-label="Close"]',
    'button._2KpZ6l._2doB4z',
  ];
  for (const sel of closeSelectors) {
    const el = document.querySelector(sel);
    if (el && el.offsetParent !== null) {
      try { el.click(); return true; } catch {}
    }
  }
  const btns = Array.from(document.querySelectorAll('button, [role="button"]'));
  for (const b of btns) {
    if (!b.offsetParent) continue;
    const t = (b.innerText || b.getAttribute('aria-label') || '').trim();
    if (/^(×|✕|x|not now|no thanks|skip|accept all|accept cookies|got it|continue)$/i.test(t)) {
      const inOverlay = b.closest('[role="dialog"], [class*="modal" i], [class*="popup" i], [class*="cookie" i], [class*="location" i]');
      if (inOverlay) {
        try { b.click(); return true; } catch {}
      }
    }
  }
  return false;
}
"""

FIND_SEARCH_BOX_JS = """
() => {
  const candidates = Array.from(document.querySelectorAll(
    'input[type="search"], input[name*="search" i], input[name="q"], input[name="k"], ' +
    'input[placeholder*="search" i], input[aria-label*="search" i], input[role="searchbox"]'
  ));
  for (const el of candidates) {
    const r = el.getBoundingClientRect();
    const s = window.getComputedStyle(el);
    if (r.width > 60 && r.height > 14 && s.visibility !== 'hidden' && s.display !== 'none' && !el.disabled) {
      el.setAttribute('data-sasayaku-search', '1');
      return true;
    }
  }
  return false;
}
"""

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
        # 2. Launch Chrome cleanly (uses installed Google Chrome on macOS/Windows,
        #    or bundled Playwright Chromium inside Docker / Hugging Face Spaces)
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        chrome_args = [
            "--disable-blink-features=AutomationControlled",
            "--disable-notifications",
        ]
        if os.path.exists("/.dockerenv") or os.environ.get("CHROME_NO_SANDBOX") == "1":
            chrome_args.extend(["--no-sandbox", "--disable-dev-shm-usage"])
        launch_kw: dict[str, Any] = {
            "user_data_dir": str(self.profile_dir),
            "headless": self.headless,
            "viewport": {"width": 1280, "height": 840},
            "user_agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            "permissions": [],  # Auto-deny geolocation/notifications popups
            "args": chrome_args,
        }
        try:
            self._context = self._pw.chromium.launch_persistent_context(
                channel="chrome", **launch_kw
            )
        except Exception:
            self._context = self._pw.chromium.launch_persistent_context(**launch_kw)
        if is_public():
            # Links, scripts and forms on a page can also point at this host.
            seen: dict[str, bool] = {}

            def guard(route):
                url = route.request.url
                host = urlparse(url).netloc
                if url.startswith(("data:", "blob:", "about:")):
                    return route.continue_()
                if host not in seen:
                    seen[host] = why_not_url(url) is None
                return route.continue_() if seen[host] else route.abort()

            self._context.route("**/*", guard)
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

    def _settle_and_inspect(self, page, tid: str, response=None) -> dict:
        try:
            page.wait_for_load_state("networkidle", timeout=3500)
        except Exception:
            page.wait_for_timeout(1200)
        try:
            if page.evaluate(DISMISS_POPUPS_JS):
                page.wait_for_timeout(400)
        except Exception:
            pass
        if page.url.startswith("http"):
            blocked = why_not_url(page.url)     # where the redirects ended
            if blocked:
                page.goto("about:blank")
                raise ValueError(blocked.removeprefix("Error: "))
        info = page.evaluate(INSPECT_JS)
        status = response.status if response is not None else 200
        looks_broken = (
            status >= 400
            or bool(ERROR_PAGE_RE.search(info["title"]))
            or bool(ERROR_PAGE_RE.search(info["text"][:500]))
        )
        return {
            "tab_id": tid,
            "title": info["title"],
            "url": info["url"],
            "status": status,
            "broken": looks_broken,
            "elements_count": len(info["elements"]),
            "preview": info["text"][:600],
        }

    @staticmethod
    def _check_url(url: str) -> None:
        """On a shared host, never open the host itself or its network."""
        blocked = why_not_url(url)
        if blocked:
            raise ValueError(blocked.removeprefix("Error: "))

    def open_tab(self, url: str) -> dict:
        self._check_url(url)

        def _do():
            ctx = self._ensure_context()
            # Reuse an existing blank tab instead of piling up empty tabs
            page = None
            tid = None
            for existing_tid, existing_p in list(self._tabs.items()):
                try:
                    if not existing_p.is_closed() and existing_p.url in ("about:blank", "chrome://newtab/"):
                        page, tid = existing_p, existing_tid
                        break
                except Exception:
                    pass
            if page is None:
                page = ctx.new_page()
                tid = self._register_page(page)
            resp = page.goto(url, wait_until="domcontentloaded", timeout=30000)
            return self._settle_and_inspect(page, tid, resp)
        return self._call(_do)

    def navigate(self, tab_id: str, url: str) -> dict:
        self._check_url(url)

        def _do():
            page = self._get_page(tab_id)
            resp = page.goto(url, wait_until="domcontentloaded", timeout=30000)
            return self._settle_and_inspect(page, tab_id, resp)
        return self._call(_do)

    def search_site(self, site: str, query: str) -> dict:
        """Open a site and search it using either a verified search URL or the
        site's real search input box (never guessing broken /search?q= URLs)."""
        key = re.sub(r"^https?://(www\.)?", "", site.strip().lower()).strip("/")
        tpl = SITE_SEARCH_URLS.get(key)
        if not tpl:
            host = key.split("/")[0]
            tpl = SITE_SEARCH_URLS.get(host) or SITE_SEARCH_URLS.get(host.split(".")[0])
        if tpl:
            url = tpl.format(q=quote_plus(query.strip()))
            return self.open_tab(url)

        # Unknown site: open homepage, dismiss popups, find real search box, type + Enter
        home = site.strip()
        if not home.startswith(("http://", "https://")):
            home = "https://" + (home if "." in home else f"www.{home}.com")
        self._check_url(home)

        def _do():
            ctx = self._ensure_context()
            page = ctx.new_page()
            tid = self._register_page(page)
            resp = page.goto(home, wait_until="domcontentloaded", timeout=30000)
            self._settle_and_inspect(page, tid, resp)
            if page.evaluate(FIND_SEARCH_BOX_JS):
                box = page.locator('[data-sasayaku-search="1"]').first
                box.click(timeout=5000)
                box.fill(query.strip())
                box.press("Enter")
                return self._settle_and_inspect(page, tid)
            return self._settle_and_inspect(page, tid, resp)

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


def _search_bing_rss(query: str, max_results: int = 6, site: str = "") -> list[dict]:
    import httpx
    import xml.etree.ElementTree as ET

    r = httpx.get(
        f"https://www.bing.com/search?q={quote_plus(query)}&format=rss&cc=IN",
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            )
        },
        timeout=8,
    )
    if r.status_code != 200 or "<item>" not in r.text:
        return []
    root = ET.fromstring(r.text)
    out: list[dict] = []
    dom = re.sub(r"^https?://(www\.)?", "", site.strip().lower()).strip("/") if site else ""
    q_clean = re.sub(r"site:\S+", "", query, flags=re.I)
    keywords = [w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", q_clean)
                if w.lower() not in ("the", "and", "for", "with", "from", "price", "india", "what", "how")]
    for it in root.findall(".//item"):
        title = (it.findtext("title") or "").strip()
        href = (it.findtext("link") or "").strip()
        body = (it.findtext("description") or "").strip()
        if not href.startswith(("http://", "https://")):
            continue
        hay = f"{title} {body} {href}".lower()
        if "bingquiz" in hay or "bing homepage quiz" in hay:
            continue
        if dom and dom not in href.lower():
            continue
        # Reject unrelated Bing default fallback items (e.g. Poki games)
        if keywords and not any(k in hay for k in keywords):
            continue
        out.append({"title": title, "href": href, "body": body})
        if len(out) >= max_results:
            break
    return out


_INDIA_STATE_CITIES = {
    "punjab": "Chandigarh, Punjab, India",
    "haryana": "Gurugram, Haryana, India",
    "rajasthan": "Jaipur, Rajasthan, India",
    "maharashtra": "Mumbai, Maharashtra, India",
    "karnataka": "Bengaluru, Karnataka, India",
    "tamil nadu": "Chennai, Tamil Nadu, India",
    "telangana": "Hyderabad, Telangana, India",
    "kerala": "Kochi, Kerala, India",
    "gujarat": "Ahmedabad, Gujarat, India",
    "west bengal": "Kolkata, West Bengal, India",
    "uttar pradesh": "Lucknow, Uttar Pradesh, India",
    "bihar": "Patna, Bihar, India",
    "madhya pradesh": "Bhopal, Madhya Pradesh, India",
    "odisha": "Bhubaneswar, Odisha, India",
    "assam": "Guwahati, Assam, India",
    "delhi": "New Delhi, India",
    "new delhi": "New Delhi, India",
}


def _fetch_live_weather(query: str) -> list[dict]:
    """Instant (<250ms) live weather lookup via Open-Meteo (with Indian city preference)
    and wttr.in fallback — works 100% standalone on AI PC, Mac, Windows, or Linux."""
    import httpx

    low = (query or "").strip().lower()
    if not re.search(r"\b(weather|temperature|temp|forecast|rain|humidity|mausam|ता[पप]मान|मौसम)\b", low):
        return []
    m = re.search(
        r"\b(?:in|at|for|of)\s+([a-zA-Z\s,]{2,40}?)(?:\s+(?:today|now|right now|currently|tomorrow|this week)\b|[?.!]*$)",
        query.strip(),
        re.I,
    )
    place = (m.group(1) if m else re.sub(r"\b(what|is|the|current|live|today|now|weather|temperature|temp|forecast|in|at|of|for)\b", " ", low)).strip(" ,?.!")
    if not place or len(place) < 2:
        return []
    p_low = place.lower()
    want_india = "india" in low or any(k in p_low for k in _INDIA_STATE_CITIES)
    search_name = place
    for state_key, rep_city in _INDIA_STATE_CITIES.items():
        if re.fullmatch(rf"{re.escape(state_key)}(?:\s*,?\s*india)?", p_low):
            search_name = rep_city.split(",")[0]
            want_india = True
            break

    # Primary: Open-Meteo Geocoding + Forecast (fast, structured, zero CAPTCHA)
    try:
        geo_name = re.sub(r",?\s*india\s*$", "", search_name, flags=re.I).strip()
        g = httpx.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": geo_name, "count": 6, "language": "en", "format": "json"},
            timeout=5,
        ).json()
        results = g.get("results") or []
        loc = None
        if want_india:
            loc = next((x for x in results if str(x.get("country_code", "")).upper() == "IN"), None)
        if loc is None and results:
            loc = results[0]
        if loc:
            w = httpx.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": loc["latitude"],
                    "longitude": loc["longitude"],
                    "current": "temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m,precipitation",
                    "daily": "temperature_2m_max,temperature_2m_min",
                    "timezone": "auto",
                    "forecast_days": 1,
                },
                timeout=5,
            ).json()
            cur = w.get("current") or {}
            daily = w.get("daily") or {}
            hi = (daily.get("temperature_2m_max") or [None])[0]
            lo = (daily.get("temperature_2m_min") or [None])[0]
            loc_lbl = ", ".join(p for p in (loc.get("name"), loc.get("admin1"), loc.get("country")) if p)
            body = (
                f"Live temperature in {loc_lbl}: {cur.get('temperature_2m')}°C "
                f"(feels like {cur.get('apparent_temperature')}°C), humidity {cur.get('relative_humidity_2m')}%, "
                f"wind {cur.get('wind_speed_10m')} km/h"
                + (f", today's high {hi}°C / low {lo}°C." if hi is not None and lo is not None else ".")
            )
            return [{"title": f"Live Weather: {loc_lbl}", "href": "https://open-meteo.com/", "body": body}]
    except Exception:
        pass

    # Fallback: wttr.in JSON
    try:
        q_loc = f"{search_name},India" if want_india and "india" not in search_name.lower() else search_name
        r = httpx.get(f"https://wttr.in/{quote_plus(q_loc)}?format=j1", timeout=6)
        if r.status_code == 200:
            cc = (r.json().get("current_condition") or [{}])[0]
            desc = ((cc.get("weatherDesc") or [{}])[0]).get("value", "")
            body = (
                f"Live weather for {q_loc}: {cc.get('temp_C')}°C (feels like {cc.get('FeelsLikeC')}°C), "
                f"{desc}, humidity {cc.get('humidity')}%, wind {cc.get('windspeedKmph')} km/h."
            )
            return [{"title": f"Live Weather: {q_loc}", "href": f"https://wttr.in/{quote_plus(q_loc)}", "body": body}]
    except Exception:
        pass
    return []


def _search_google_news_rss(query: str, max_results: int = 5) -> list[dict]:
    import httpx
    import xml.etree.ElementTree as ET

    r = httpx.get(
        "https://news.google.com/rss/search",
        params={"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
        headers={"User-Agent": "SasayakuVoiceAgent/1.0"},
        timeout=7,
    )
    if r.status_code != 200 or "<item>" not in r.text:
        return []
    root = ET.fromstring(r.text)
    out = []
    for it in root.findall(".//item")[:max_results]:
        title = (it.findtext("title") or "").strip()
        href = (it.findtext("link") or "").strip()
        pub = (it.findtext("pubDate") or "").strip()
        if title and href:
            out.append({"title": title, "href": href, "body": f"Published {pub}." if pub else title})
    return out


def _search_wikipedia(query: str, max_results: int = 3) -> list[dict]:
    import httpx

    cleaned_q = re.sub(
        r"\b(current|live|today|now|latest|news|weather|temperature|temp|price|cost|what|is|the|in)\b",
        " ",
        query,
        flags=re.I,
    )
    cleaned_q = re.sub(r"\s+", " ", cleaned_q).strip() or query
    r = httpx.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "list": "search", "srsearch": cleaned_q, "format": "json", "srlimit": max_results},
        headers={"User-Agent": "SasayakuVoiceAgent/1.0"},
        timeout=6,
    )
    if r.status_code != 200:
        return []
    hits = (r.json().get("query") or {}).get("search") or []
    out = []
    for h in hits:
        title = h.get("title", "")
        snippet = re.sub(r"<[^>]+>", "", h.get("snippet", ""))
        out.append({
            "title": f"{title} - Wikipedia",
            "href": f"https://en.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'))}",
            "body": snippet,
        })
    return out


def _run_ddgs(query: str, max_results: int = 6, site: str = "") -> list[dict]:
    results: list[dict] = []
    # Tier 0: Instant Live Weather API (Open-Meteo + wttr.in) — 100% standalone, zero browser!
    if not site:
        try:
            wx = _fetch_live_weather(query)
            if wx:
                results.extend(wx)
        except Exception:
            pass

    # Tier 1: Multi-engine DDGS (Google / Bing / Yahoo — works standalone on AI PC without Chrome!)
    try:
        from ddgs import DDGS
        for bk in ("google", "bing", "yahoo", "auto"):
            try:
                raw = DDGS(timeout=6).text(query, region="in-en", max_results=max_results + 2, backend=bk)
                clean = [
                    r for r in (raw or [])
                    if str(r.get("href") or r.get("url") or "").startswith(("http://", "https://"))
                ]
                if clean:
                    results.extend(clean[:max_results])
                    break
            except Exception:
                continue
    except Exception:
        pass

    # Tier 2: Fast Bing RSS fallback
    if len(results) < 2:
        try:
            rows = _search_bing_rss(query, max_results=max_results, site=site)
            if rows:
                results.extend(rows)
        except Exception:
            pass

    # Tier 3: Google News RSS (instant live India & world news)
    if not site and (len(results) < 2 or re.search(r"\b(news|latest|today|breaking|match|score|update|election|stock)\b", query, re.I)):
        try:
            gnews = _search_google_news_rss(query, max_results=min(4, max_results))
            if gnews:
                results.extend(gnews)
        except Exception:
            pass

    # Tier 4: Cleaned Wikipedia API (science, medicine, concepts)
    if not results and not site:
        try:
            wiki = _search_wikipedia(query, max_results=min(4, max_results))
            if wiki:
                results.extend(wiki)
        except Exception:
            pass

    return results[:max_results]


@mcp.tool
def web_search(query: str, site: str = "", max_results: int = 6) -> str:
    """Fast, reliable live web search (Bing RSS + open-source DDGS + Wikipedia API).
    ALWAYS call this FIRST before opening URLs in Chrome so you get REAL verified links,
    current prices, news, and facts instead of guessing broken URLs.
    Optional `site` restricts search to a domain (e.g. 'croma.com', 'flipkart.com', 'pubmed.ncbi.nlm.nih.gov')."""
    q = query.strip()
    if not q:
        return "Error: search query is empty."
    if site.strip():
        dom = re.sub(r"^https?://(www\.)?", "", site.strip()).strip("/")
        q = f"site:{dom} {q}"
    try:
        rows = _run_ddgs(q, max_results=max(1, min(int(max_results), 10)), site=site)
    except Exception as exc:
        return f"Web search error ({type(exc).__name__}: {exc}). Try chrome_search_site instead."
    if not rows:
        return f"No web results found for '{q}'. Try broader keywords or chrome_search_site."
    lines = []
    for i, r in enumerate(rows, 1):
        title = (r.get("title") or "").strip()
        href = (r.get("href") or r.get("url") or "").strip()
        body = (r.get("body") or r.get("snippet") or "").strip()
        lines.append(f"{i}. {title}\n   URL: {href}\n   {body[:280]}")
    return "\n\n".join(lines)


@mcp.tool
def web_fetch(url: str) -> str:
    """Fast lightweight reader for any web page URL (articles, specs, Wikipedia, PubMed)
    without opening a Chrome tab. Returns clean readable text; if a site blocks direct fetch
    or needs JavaScript, tells you to use chrome_open_tab."""
    import httpx
    from bs4 import BeautifulSoup

    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        return "Error: URL must start with http:// or https://."
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-IN,en;q=0.9",
    }
    try:
        # Redirects are followed one by one: each stop is checked too.
        target = url.strip()
        for _ in range(8):
            blocked = why_not_url(target)
            if blocked:
                return blocked
            r = httpx.get(target, headers=headers, timeout=15)
            if not r.has_redirect_location:
                break
            target = str(r.next_request.url)
        else:
            return f"Could not fetch {url} (too many redirects)."
    except httpx.HTTPError as exc:
        return f"Could not fetch {url} ({type(exc).__name__}). Use chrome_open_tab('{url}') instead."
    if r.status_code >= 400:
        return (
            f"HTTP {r.status_code} for {url} (page missing or blocked). "
            f"Do NOT guess URLs — call web_search to get the real link."
        )
    soup = BeautifulSoup(r.text, "lxml")
    title = (soup.title.string or "").strip() if soup.title and soup.title.string else ""
    for bad in soup(["script", "style", "noscript", "svg", "nav", "footer", "header"]):
        bad.decompose()
    text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()
    if len(text) < 120:
        return (
            f"{title} ({r.url}) appears JS-rendered or empty ({len(text)} chars). "
            f"Call chrome_open_tab('{r.url}') to view it in Chrome."
        )
    return f"Title: {title}\nURL: {r.url}\n\n{text[:8000]}"


@mcp.tool
def chrome_search_site(site: str, query: str) -> str:
    """Search a specific website reliably in Chrome (knows verified search URLs for
    Amazon.in, Flipkart, Croma, Reliance Digital, Vijay Sales, 1mg, PharmEasy, YouTube,
    Wikipedia, PubMed, Google — and for any other site uses its real search input box)."""
    info = _controller.search_site(site, query)
    warn = (
        " WARNING: page looks like a 404/error page — call web_search instead!"
        if info.get("broken") else ""
    )
    return (
        f"Tab {info['tab_id']}: {info['title']} ({info['url']}) [HTTP {info.get('status', 200)}].{warn}\n"
        f"{info['elements_count']} interactive elements.\nPreview: {info['preview'][:450]}"
    )


@mcp.tool
def chrome_list_tabs() -> str:
    """List all open Chrome tabs with their tab_id, title, and URL."""
    tabs = _controller.list_tabs()
    if not tabs:
        return "No tabs open yet. Call web_search first or chrome_search_site / chrome_open_tab."
    return "\n".join(f"[{t['tab_id']}] {t['title']} — {t['url']}" for t in tabs)


@mcp.tool
def chrome_open_tab(url: str) -> str:
    """Open a verified URL in Chrome (reuses blank tabs, auto-dismisses popups) and return its tab_id and preview."""
    info = _controller.open_tab(url)
    warn = (
        " WARNING: page returned a 404/error page — do NOT guess URLs; call web_search or chrome_search_site!"
        if info.get("broken") else ""
    )
    return (
        f"Opened tab {info['tab_id']}: {info['title']} ({info['url']}) [HTTP {info.get('status', 200)}].{warn}\n"
        f"{info['elements_count']} interactive elements.\nPreview: {info['preview'][:450]}"
    )


@mcp.tool
def chrome_navigate(tab_id: str, url: str) -> str:
    """Navigate an existing Chrome tab to a new URL."""
    info = _controller.navigate(tab_id, url)
    warn = " WARNING: looks like a 404/error page — call web_search instead!" if info.get("broken") else ""
    return f"Tab {info['tab_id']} navigated to {info['title']} ({info['url']}) [HTTP {info.get('status', 200)}].{warn}"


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
