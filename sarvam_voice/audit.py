"""Tamper-evident SHA-256 hash-chained Enterprise Audit Log & Governance Policy.

Records every voice turn, Skydive desktop action, Sarvam Prism safety decision,
maker-checker approval, and Document AI scan with cryptographic hash chaining
(`prev_hash` -> `entry_hash`) so enterprises can verify integrity and export
audit reports for compliance (SOC 2 / ISO 42001 / EU AI Act Art. 14).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import threading
from datetime import datetime
from pathlib import Path

from sarvam_voice.ledger import IST, ROOT

GENESIS_HASH = "0" * 64


class EnterpriseAuditLog:
    def __init__(self, path: Path | None = None):
        env_dir = os.environ.get("SASAYAKU_DATA_DIR", "").strip()
        default_path = (Path(env_dir) / "enterprise_audit.jsonl") if env_dir else (ROOT / "enterprise_audit.jsonl")
        self.path = path or default_path
        self._lock = threading.Lock()
        self.policy: dict = {
            "role": "Executive Co-Pilot",
            "prism_threshold": 0.55,
            "maker_checker_enabled": True,
            "zero_retention_media": True,
            "allow_desktop_control": True,
            "department": "Operations",
        }

    def _last_hash(self) -> str:
        if not self.path.exists():
            return GENESIS_HASH
        last = GENESIS_HASH
        try:
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rec = json.loads(line)
                        last = rec.get("entry_hash", last)
        except Exception:
            pass
        return last

    @staticmethod
    def _compute_hash(payload: dict) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def record(
        self,
        *,
        event_type: str,
        action: str,
        decision: str = "EXECUTED",
        domain: str = "voice",
        risk_probability: float | None = None,
        actor_role: str | None = None,
        detail: str = "",
        mode: str = "cloud",
    ) -> dict:
        with self._lock:
            prev = self._last_hash()
            base = {
                "at": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
                "event_type": event_type[:64],
                "action": (action or "")[:240],
                "decision": decision[:48],
                "domain": domain[:48],
                "risk_probability": round(float(risk_probability), 4) if risk_probability is not None else None,
                "actor_role": (actor_role or self.policy.get("role") or "Employee")[:64],
                "department": str(self.policy.get("department") or "Operations")[:48],
                "mode": mode[:24],
                "detail": (detail or "")[:360],
                "prev_hash": prev,
            }
            entry_hash = self._compute_hash(base)
            rec = {**base, "entry_hash": entry_hash}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return rec

    def entries(self, limit: int = 100) -> list[dict]:
        with self._lock:
            if not self.path.exists():
                return []
            rows: list[dict] = []
            try:
                with self.path.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            rows.append(json.loads(line))
            except Exception:
                return []
            return list(reversed(rows[-limit:]))

    def verify_chain(self) -> dict:
        """Recompute SHA-256 chain from genesis to latest entry to prove zero tampering."""
        with self._lock:
            if not self.path.exists():
                return {"valid": True, "count": 0, "head_hash": GENESIS_HASH}
            prev = GENESIS_HASH
            count = 0
            try:
                with self.path.open("r", encoding="utf-8") as f:
                    for idx, line in enumerate(f, 1):
                        line = line.strip()
                        if not line:
                            continue
                        rec = json.loads(line)
                        stored = rec.get("entry_hash", "")
                        if rec.get("prev_hash") != prev:
                            return {"valid": False, "count": count, "broken_at": idx, "head_hash": prev}
                        base = {k: v for k, v in rec.items() if k != "entry_hash"}
                        if self._compute_hash(base) != stored:
                            return {"valid": False, "count": count, "broken_at": idx, "head_hash": prev}
                        prev = stored
                        count += 1
            except Exception as exc:
                return {"valid": False, "count": count, "error": str(exc), "head_hash": prev}
            return {"valid": True, "count": count, "head_hash": prev}

    def export_csv(self) -> str:
        rows = list(reversed(self.entries(limit=1000)))
        buf = io.StringIO()
        cols = ["at", "actor_role", "department", "event_type", "domain", "action",
                "decision", "risk_probability", "mode", "detail", "entry_hash"]
        w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
        return buf.getvalue()

    def update_policy(self, patch: dict) -> dict:
        with self._lock:
            if "role" in patch and str(patch["role"]).strip():
                self.policy["role"] = str(patch["role"]).strip()[:64]
            if "department" in patch and str(patch["department"]).strip():
                self.policy["department"] = str(patch["department"]).strip()[:48]
            if "prism_threshold" in patch:
                try:
                    self.policy["prism_threshold"] = max(0.1, min(0.95, round(float(patch["prism_threshold"]), 2)))
                except (TypeError, ValueError):
                    pass
            for flag in ("maker_checker_enabled", "zero_retention_media", "allow_desktop_control"):
                if flag in patch:
                    self.policy[flag] = bool(patch[flag])
            return dict(self.policy)
