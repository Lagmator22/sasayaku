"""Every paid Sarvam call, its estimated cost in rupees, and a hard cap.

A call must fit under the cap BEFORE it is sent. Entries live in
.credits.jsonl on the machine that makes the calls; `python -m
sarvam_voice.ledger` turns them into CREDITS.md. No text, audio or key is
ever written here.

Prices: docs.sarvam.ai pricing page, pay-as-you-go, read on 2026-12-26.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / ".credits.jsonl"
IST = timezone(timedelta(hours=5, minutes=30))

STT_PER_MINUTE = 0.49
TTS_PER_1K_CHARS = {"bulbul:v4-flash": 2.00, "bulbul:v3": 3.00}
LLM_PER_1M = {
    "sarvam-105b": (10.0, 25.0),
    "sarvam-105b-conversations": (10.0, 25.0),
    "sarvam-30b": (5.0, 15.0),
    "gemma4": (35.0, 90.0),
    "qwen38-27b": (18.0, 230.0),
}  # input, output
DOC_AI_EXTRACT_PER_PAGE = 1.00       # basic mode, per page
TRANSLATE_PER_1K_CHARS = 2.00        # formal/colloquial, per 1,000 chars

UNKNOWN_TTS_PRICE = 5.00     # early-access voices have no published price
DEFAULT_CAP = 450.0


class BudgetExceeded(RuntimeError):
    pass


def stt_cost(seconds: float) -> float:
    return seconds / 60 * STT_PER_MINUTE


def tts_cost(model: str, chars: int) -> float:
    return chars / 1000 * TTS_PER_1K_CHARS.get(model, UNKNOWN_TTS_PRICE)


def llm_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Upper bound: cached input is cheaper, and is billed here in full."""
    price_in, price_out = LLM_PER_1M.get(model, (10.0, 25.0))
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1e6


def doc_ai_cost(pages: int = 1) -> float:
    return max(1, pages) * DOC_AI_EXTRACT_PER_PAGE


def translate_cost(chars: int) -> float:
    return chars / 1000 * TRANSLATE_PER_1K_CHARS


class Ledger:
    def __init__(self, path: Path = LOG, cap: float | None = None):
        self.path = Path(path)
        self.cap = cap if cap is not None else float(
            os.environ.get("SARVAM_BUDGET_INR", DEFAULT_CAP))
        self._lock = threading.Lock()

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in
                self.path.read_text(encoding="utf-8").splitlines() if line]

    def spent(self) -> float:
        return sum(e["inr"] for e in self.entries())

    def check(self, estimate: float) -> None:
        spent = self.spent()
        if spent + estimate > self.cap:
            raise BudgetExceeded(
                f"Stopped before a paid call: Rs {spent:.2f} is spent and the "
                f"testing cap is Rs {self.cap:.0f}.")

    def record(self, product: str, units: str, inr: float, note: str = "") -> None:
        entry = {"at": datetime.now(IST).strftime("%Y-%m-%d %H:%M"),
                 "product": product, "units": units, "inr": round(inr, 5)}
        if note:
            entry["note"] = note
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def render(entries: list[dict], cap: float) -> str:
    total = sum(e["inr"] for e in entries)
    lines = ["# Sarvam credit log", "",
             f"Estimated spend: **Rs {total:.2f}** of a Rs {cap:.0f} testing "
             f"cap, over {len(entries)} paid calls.", "",
             "Costs are estimates from Sarvam's published pay-as-you-go prices, "
             "not from the billing dashboard. Cached replies are free and are "
             "not listed.", "",
             "| Time (IST) | Product | Usage | Rs (est.) | Note |",
             "|---|---|---|---:|---|"]
    lines += [f"| {e['at']} | {e['product']} | {e['units']} | {e['inr']:.4f} "
              f"| {e.get('note', '')} |" for e in entries]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ledger = Ledger()
    (ROOT / "CREDITS.md").write_text(render(ledger.entries(), ledger.cap),
                                     encoding="utf-8")
    print(f"CREDITS.md written: Rs {ledger.spent():.2f} of {ledger.cap:.0f}")
