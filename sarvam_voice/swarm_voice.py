"""Multi-agent voice orchestration & real-time duplex VoiceEventBus.

Enables:
- Main agent delegating tasks to specialist voice subagents (`scholar` for
  page-cited books/diagrams, `chrome` for multi-tab Chrome automation,
  `planner` for tasks/reminders/drafts) in parallel.
- Audible agent-to-agent dialogue: main speaks the handoff, each subagent
  replies in a distinct voice profile when it reports or completes its task.
- Proactive background notifications: when a background Chrome/book job finishes
  OR a scheduled reminder becomes due, the bus pushes an SSE event with spoken
  audio so Sasayaku automatically speaks back.
"""
from __future__ import annotations

import base64
import queue
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from sarvam_voice.ledger import IST
from sarvam_voice.local_speech import OfflineTTSRequired
from sarvam_voice.speech import SpeechError, spoken_language

# Distinct voice profiles so the user can hear Main vs Scholar vs Chrome vs Planner.
AGENT_PROFILES = {
    "main": {
        "label": "Sasayaku Lead",
        "color": "#0d6b50",
        "say_voice": {"hi-IN": "Lekha", "ta-IN": "Vani", "en-IN": "Rishi"},
        "pitch": 1.0,
        "rate": 1.0,
    },
    "scholar": {
        "label": "Scholar Agent (Books & Vision)",
        "color": "#2563eb",
        "say_voice": {"hi-IN": "Lekha", "ta-IN": "Vani", "en-IN": "Samantha"},
        "pitch": 1.08,
        "rate": 0.96,
    },
    "chrome": {
        "label": "Chrome Agent (Browser Tabs)",
        "color": "#b45309",
        "say_voice": {"hi-IN": "Lekha", "ta-IN": "Vani", "en-IN": "Daniel"},
        "pitch": 0.90,
        "rate": 1.05,
    },
    "planner": {
        "label": "Planner Agent (Tasks & Reminders)",
        "color": "#7c3aed",
        "say_voice": {"hi-IN": "Lekha", "ta-IN": "Vani", "en-IN": "Karen"},
        "pitch": 1.04,
        "rate": 1.02,
    },
}


class VoiceEventBus:
    """Thread-safe pub/sub bus streaming live multi-agent & reminder events over SSE."""

    def __init__(self, speech=None, max_history: int = 80):
        self.speech = speech
        self._max_history = max_history
        self._lock = threading.Lock()
        self._seq = 0
        self._pos = 0               # of the newest event a page can read
        self._history: list[dict] = []
        self._subs: list[queue.Queue] = []

    def _attach_audio(self, event: dict, speak: bool) -> dict:
        text = (event.get("text") or "").strip()
        if not speak or not text:
            return event
        lang = event.get("language") or spoken_language(text, None)
        event["language"] = lang
        if self.speech is None:
            event["speak_local"] = True
            return event
        try:
            spoken = self.speech.speak(text, lang)
            event["wav"] = base64.b64encode(spoken["audio"]).decode("ascii")
            event["language"] = spoken.get("language", lang)
        except (OfflineTTSRequired, SpeechError, Exception):
            event["speak_local"] = True
        return event

    def publish(self, kind: str, from_agent: str, text: str, *,
                to_agent: str = "user", job_id: str = "",
                language: str | None = None, speak: bool = True,
                extra: dict | None = None) -> dict:
        profile = AGENT_PROFILES.get(from_agent, AGENT_PROFILES["main"])
        with self._lock:
            self._seq += 1
            seq = self._seq
        event = {
            "id": seq,
            "type": kind,
            "from_agent": from_agent,
            "to_agent": to_agent,
            "label": profile["label"],
            "color": profile["color"],
            "pitch": profile["pitch"],
            "rate": profile["rate"],
            "job_id": job_id,
            "text": text,
            "at": datetime.now(IST).strftime("%H:%M:%S"),
            **(extra or {}),
        }
        if language:
            event["language"] = language
        event = self._attach_audio(event, speak=speak)
        with self._lock:
            # Counted here, not above: the sound of an earlier event can take
            # longer, and a page that asks for "after 6" would never get 5.
            self._pos += 1
            event["pos"] = self._pos
            self._history.append(event)
            if len(self._history) > self._max_history:
                self._history = self._history[-self._max_history:]
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(event)
            except queue.Full:
                pass
        return event

    @property
    def pos(self) -> int:
        with self._lock:
            return self._pos

    def after(self, pos: int) -> list[dict]:
        """Events a page has not read. A page that is ahead of us read them
        from a server that has restarted since: it gets them all."""
        with self._lock:
            start = 0 if pos > self._pos else pos
            return [e for e in self._history if e["pos"] > start]

    def recent(self, limit: int = 20) -> list[dict]:
        with self._lock:
            return list(self._history[-limit:])

    def subscribe(self) -> tuple[queue.Queue, Callable[[], None]]:
        q: queue.Queue = queue.Queue(maxsize=64)
        with self._lock:
            self._subs.append(q)

        def unsubscribe() -> None:
            with self._lock:
                if q in self._subs:
                    self._subs.remove(q)

        return q, unsubscribe


class SubagentSwarm:
    """Runs specialist voice subagents concurrently and narrates handoffs and completions."""

    def __init__(self, bus: VoiceEventBus,
                 runners: dict[str, Callable[[str], str]] | None = None,
                 max_workers: int = 4):
        self.bus = bus
        self._runners: dict[str, Callable[[str], str]] = dict(runners or {})
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="sasayaku-sub")
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}

    def register(self, name: str, runner: Callable[[str], str]) -> None:
        self._runners[name] = runner

    def jobs(self) -> list[dict]:
        with self._lock:
            return [dict(j) for j in self._jobs.values()]

    def dispatch(self, agent: str, task: str, *,
                 from_agent: str = "main",
                 announce: bool = True,
                 speak_result: bool = True) -> dict:
        """Start one specialist subagent in the background and return its job handle."""
        if agent not in self._runners:
            raise ValueError(f"Unknown subagent '{agent}'. Available: {sorted(self._runners)}")
        job_id = f"job_{uuid.uuid4().hex[:8]}"
        job = {
            "job_id": job_id,
            "agent": agent,
            "task": task,
            "status": "running",
            "result": None,
            "error": None,
            "started_at": datetime.now(IST).strftime("%H:%M:%S"),
        }
        with self._lock:
            self._jobs[job_id] = job
        if announce:
            label = AGENT_PROFILES.get(agent, {}).get("label", agent)
            self.bus.publish(
                "agent_dispatch",
                from_agent=from_agent,
                to_agent=agent,
                job_id=job_id,
                text=f"Handing to {label}: {task}",
                speak=True,
            )

        def _work() -> None:
            try:
                answer = str(self._runners[agent](task)).strip()
                with self._lock:
                    job["status"] = "done"
                    job["result"] = answer
                self.bus.publish(
                    "agent_done",
                    from_agent=agent,
                    to_agent=from_agent,
                    job_id=job_id,
                    text=answer,
                    speak=speak_result,
                    extra={"task": task},
                )
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                with self._lock:
                    job["status"] = "error"
                    job["error"] = err
                self.bus.publish(
                    "agent_error",
                    from_agent=agent,
                    to_agent=from_agent,
                    job_id=job_id,
                    text=f"Task failed: {err}",
                    speak=speak_result,
                    extra={"task": task},
                )

        self._pool.submit(_work)
        return dict(job)

    def dispatch_parallel(self, tasks: list[dict], *,
                          from_agent: str = "main") -> list[dict]:
        """Fan out multiple subagent tasks concurrently (e.g. Chrome Tab 1 + Tab 2 + Scholar)."""
        started = []
        if len(tasks) > 1:
            summary = ", ".join(f"{t['agent']}: {t['task'][:50]}" for t in tasks)
            self.bus.publish(
                "agent_dispatch",
                from_agent=from_agent,
                to_agent="swarm",
                text=f"Starting {len(tasks)} agents in parallel — {summary}",
                speak=True,
            )
        for item in tasks:
            started.append(self.dispatch(
                item["agent"],
                item["task"],
                from_agent=from_agent,
                announce=(len(tasks) == 1),
                speak_result=True,
            ))
        return started

    def wait_all(self, job_ids: list[str], timeout: float = 60.0) -> list[dict]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                states = [dict(self._jobs[jid]) for jid in job_ids if jid in self._jobs]
            if all(s["status"] in ("done", "error") for s in states):
                return states
            time.sleep(0.05)
        with self._lock:
            return [dict(self._jobs[jid]) for jid in job_ids if jid in self._jobs]

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class ReminderWatcher:
    """Polls `TaskStore.due()` and proactively speaks due reminders over `VoiceEventBus`."""

    def __init__(self, store, bus: VoiceEventBus, interval_s: float = 5.0,
                 someone_there: Callable[[], bool] | None = None):
        self.store = store
        # A reminder said to an empty room is lost: it waits for the person.
        self.someone_there = someone_there or (lambda: True)
        self.bus = bus
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="sasayaku-reminders"
        )
        self._thread.start()

    def check_once(self) -> list[dict]:
        fired = []
        if not self.someone_there():
            return fired
        for due in self.store.due():
            taken = self.store.take(due["id"])
            if taken is None:
                continue
            lang = spoken_language(taken["text"], None)
            prefix = "याद दिला रही हूँ: " if lang == "hi-IN" else "Reminder: "
            ev = self.bus.publish(
                "reminder_due",
                from_agent="planner",
                to_agent="user",
                text=prefix + taken["text"],
                language=lang,
                speak=True,
                extra={"reminder_id": taken["id"], "reminder_text": taken["text"]},
            )
            fired.append(ev)
        return fired

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.check_once()
            except Exception:
                pass

    def stop(self) -> None:
        self._stop.set()
