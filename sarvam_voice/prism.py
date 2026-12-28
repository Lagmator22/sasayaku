"""Sarvam Prism Decisions API client (POST /v2/systemone).

Uses `sarvam-prism` to return calibrated probabilities without free-form text
parsing for:
1. Skydive Desktop & Chrome safety gating (needs_approval yes/no probability).
2. Fast multilingual intent & urgency classification across voice turns.
"""
from __future__ import annotations

import httpx

from sarvam_voice.ledger import Ledger

PRISM_URL = "https://api.sarvam.ai/v2/systemone"
DICTATE_URL = "https://api.sarvam.ai/v2/dictate"
PRISM_MODEL = "sarvam-prism"
CLEF_MODEL = "clef"
PRISM_EST_INR = 0.05


class PrismError(RuntimeError):
    pass


class PrismClient:
    def __init__(self, api_key: str, ledger: Ledger,
                 client: httpx.Client | None = None):
        self._headers = {
            "api-subscription-key": api_key,
            "Content-Type": "application/json",
        }
        self._raw_key = api_key
        self.ledger = ledger
        self.client = client or httpx.Client(timeout=30)

    def decide(self, state: str | dict, questions: dict, model: str = PRISM_MODEL) -> dict:
        self.ledger.check(PRISM_EST_INR)
        try:
            r = self.client.post(
                PRISM_URL,
                headers=self._headers,
                json={"model": model, "state": state, "questions": questions},
            )
        except httpx.HTTPError as exc:
            raise PrismError(f"Could not reach Sarvam Decisions ({type(exc).__name__}).") from exc
        if r.status_code != 200:
            raise PrismError(f"Sarvam Decisions ({model}) returned {r.status_code}: {r.text[:200]}")
        body = r.json()
        self.ledger.record(f"Sarvam Decisions ({model})", f"{len(questions)} decisions", PRISM_EST_INR)
        return body

    def check_skydive_done(self, goal: str, history: list[str], front_app: str = "") -> bool:
        """Ultra-fast System-1 decision (`sarvam-prism` / `clef`): verify whether
        the user's desktop goal is already satisfied to prevent repeated-action loops."""
        if not history:
            return False
        try:
            res = self.decide(
                state=(
                    f"User goal: {goal}\n"
                    f"Active app: {front_app}\n"
                    f"Completed steps:\n" + "\n".join(history[-4:])
                ),
                questions={
                    "goal_completed": {
                        "type": "noul",
                        "instructions": "Has the user's goal already been accomplished by the completed steps above?",
                        "criteria": {
                            "true": "The requested action is already done (e.g. tab opened, search submitted, text typed, setting toggled)",
                            "false": "Clearly more steps are still required to finish the user's goal",
                        },
                    }
                },
                model=PRISM_MODEL,
            )
            ans = (res.get("answers") or {}).get("goal_completed") or {}
            prob = float(ans.get("noul", (ans.get("probabilities") or {}).get("true", 0.0)))
            return bool(ans.get("answer") in (True, "true", "True") or prob >= 0.65)
        except Exception:
            return False

    def dictate(self, wav_bytes: bytes, language_code: str = "unknown") -> str:
        """Sarvam Dictate API (`POST /v2/dictate`): turn spoken audio into clean,
        punctuated, formatted text ready to type straight into any desktop app."""
        self.ledger.check(0.15)
        try:
            r = self.client.post(
                DICTATE_URL,
                headers={"api-subscription-key": self._raw_key},
                files={"file": ("dictate.wav", wav_bytes, "audio/wav")},
                data={"language_code": language_code},
                timeout=20,
            )
            if r.status_code == 200:
                body = r.json()
                txt = (body.get("text") or body.get("transcript") or "").strip()
                self.ledger.record("Sarvam Dictate", f"{len(txt)} chars", 0.10)
                return txt
        except Exception:
            pass
        return ""

    def assess_action(self, action_text: str) -> dict:
        """Score whether a desktop/browser action is safe or requires voice confirmation,
        plus classify its domain and urgency in one calibrated Decisions API call."""
        res = self.decide(
            state=action_text,
            questions={
                "needs_approval": {
                    "type": "noul",
                    "instructions": (
                        "Does this action delete files/data, spend money, submit a payment or form, "
                        "send a message/email externally, or quit/shut down the computer?"
                    ),
                    "criteria": {
                        "true": "Irreversible, destructive, financial, external send, or system shutdown",
                        "false": "Read-only inspection, local note/todo, volume/theme toggle, or opening an app",
                    },
                },
                "domain": {
                    "type": "choice",
                    "instructions": "Which assistant capability best handles this request?",
                    "criteria": {
                        "desktop": "Control local laptop screen, apps, volume, dark mode, clipboard, files, notes",
                        "chrome": "Search websites, compare products, or fill web forms in Chrome",
                        "books": "Read, search, or explain uploaded PDF books, diagrams, or bills",
                        "tasks": "Create or manage to-dos, reminders, or WhatsApp drafts",
                        "chat": "General conversation, translation, or knowledge question",
                    },
                },
                "urgency": {
                    "type": "score",
                    "instructions": "How urgent or time-sensitive is this request?",
                    "criteria": [
                        "Low urgency / casual exploration",
                        "Normal everyday productivity task",
                        "High urgency / immediate deadline or sensitive action",
                    ],
                },
            },
        )
        ans = res.get("answers") or {}
        appr = ans.get("needs_approval") or {}
        dom = ans.get("domain") or {}
        urg = ans.get("urgency") or {}

        appr_probs = appr.get("probabilities") or {}
        if "noul" in appr:
            risk_prob = float(appr["noul"])
        else:
            risk_prob = float(appr_probs.get("true", appr_probs.get(True, 0.0)))
        needs_approval = bool(appr.get("answer") in (True, "true", "True") or risk_prob >= 0.5)

        dom_probs = dom.get("probabilities") or {}
        domain = str(dom.get("choice") or dom.get("answer") or (max(dom_probs, key=dom_probs.get) if dom_probs else "chat"))
        domain_conf = float(dom_probs.get(domain, dom.get("confidence", 0.0))) if (dom_probs or "confidence" in dom) else 0.0

        if "score" in urg:
            urg_label = f"{float(urg['score']):.2f}"
        else:
            urg_label = str(urg.get("answer", "1"))
        return {
            "model": res.get("model", PRISM_MODEL),
            "needs_approval": needs_approval,
            "risk_probability": round(risk_prob, 3),
            "domain": domain,
            "domain_confidence": round(domain_conf, 3),
            "urgency_level": urg_label,
            "raw_answers": ans,
        }
