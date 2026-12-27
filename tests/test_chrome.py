"""Real end-to-end tests for multi-tab Chrome automation (`sarvam_voice/chrome_mcp.py`).
Serves a local HTML medical-fellowship application form + bill-pay page and drives
real headless Chrome via Playwright to verify multi-tab work, indexed inspection,
bulk form filling, password/submit safety guardrails, and confirmed submission."""
from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sarvam_voice.chrome_mcp import ChromeController

FORM_HTML = b"""<!doctype html>
<html><head><title>MBBS Fellowship Application</title></head>
<body>
  <h1>AIIMS Fellowship Form</h1>
  <form id="app" onsubmit="event.preventDefault(); document.getElementById('out').innerText='SUBMITTED:' + document.getElementById('name').value + ':' + document.getElementById('dept').value;">
    <label for="name">Full Name</label>
    <input id="name" name="full_name" type="text" placeholder="Dr. Name"><br>
    <label for="email">Email</label>
    <input id="email" name="email" type="email"><br>
    <label for="dept">Department</label>
    <select id="dept" name="department">
      <option value="Pathology">Pathology</option>
      <option value="Cardiology">Cardiology</option>
      <option value="Pediatrics">Pediatrics</option>
    </select><br>
    <label for="pwd">Portal Password</label>
    <input id="pwd" name="password" type="password"><br>
    <button type="submit">Submit Application</button>
  </form>
  <div id="out">PENDING</div>
</body></html>"""

BILL_HTML = b"""<!doctype html>
<html><head><title>Kaveri Electricity Bill Portal</title></head>
<body>
  <h1>Pay Electricity Bill</h1>
  <label for="acct">Account Number</label>
  <input id="acct" name="account_number" type="text"><br>
  <label for="amt">Amount INR</label>
  <input id="amt" name="amount" type="text"><br>
  <button type="button" onclick="document.getElementById('status').innerText='PAID'">Pay Now</button>
  <div id="status">UNPAID</div>
</body></html>"""


@pytest.fixture
def demo_sites():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = BILL_HTML if self.path == "/bill" else FORM_HTML
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_chrome_multi_tab_fill_and_safety_guardrails(demo_sites, tmp_path):
    ctrl = ChromeController(cdp_url="", headless=True, profile_dir=tmp_path / "prof")
    try:
        # Open two tabs simultaneously (simulating multi-agent Chrome work)
        t1 = ctrl.open_tab(f"{demo_sites}/form")
        t2 = ctrl.open_tab(f"{demo_sites}/bill")
        tabs = ctrl.list_tabs()
        ids = {t["tab_id"] for t in tabs}
        assert t1["tab_id"] in ids and t2["tab_id"] in ids

        # Inspect Tab 1 & fill form fields; password MUST be skipped for safety
        fill1 = ctrl.fill_form(t1["tab_id"], {
            "Full Name": "Dr. Ananya Sharma",
            "Email": "ananya@example.org",
            "Department": "Cardiology",
            "Portal Password": "should-not-be-typed",
        })
        assert len(fill1["filled"]) == 3
        assert len(fill1["skipped"]) == 1 and "sensitive" in fill1["skipped"][0]

        # Fill Tab 2 concurrently (bill portal)
        fill2 = ctrl.fill_form(t2["tab_id"], {
            "Account Number": "SAMPLE-9901",
            "Amount INR": "1485",
        })
        assert len(fill2["filled"]) == 2

        # Clicking Submit Application without confirm_submit MUST pause for voice confirmation
        snap1 = ctrl.inspect(t1["tab_id"])
        submit_el = next(e for e in snap1["elements"] if "Submit" in e["text"])
        blocked = ctrl.click(t1["tab_id"], submit_el["id"], confirm_submit=False)
        assert blocked.get("needs_confirmation") is True
        assert "PENDING" in ctrl.inspect(t1["tab_id"])["text"]

        # After explicit confirmation, click succeeds and submits the form
        ok = ctrl.click(t1["tab_id"], submit_el["id"], confirm_submit=True)
        assert ok["ok"] is True
        after_text = ctrl.inspect(t1["tab_id"])["text"]
        assert "SUBMITTED:Dr. Ananya Sharma:Cardiology" in after_text

        # Pay Now on Tab 2 also pauses without confirmation
        snap2 = ctrl.inspect(t2["tab_id"])
        pay_el = next(e for e in snap2["elements"] if "Pay Now" in e["text"])
        pay_blocked = ctrl.click(t2["tab_id"], pay_el["id"], confirm_submit=False)
        assert pay_blocked.get("needs_confirmation") is True

        assert ctrl.close_tab(t2["tab_id"])["ok"] is True
    finally:
        ctrl.close()
