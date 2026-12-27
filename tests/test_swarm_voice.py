"""Tests for multi-agent voice orchestration, parallel subagents, and proactive reminders."""
from __future__ import annotations

import time
from datetime import timedelta

from sarvam_voice.swarm_voice import ReminderWatcher, SubagentSwarm, VoiceEventBus
from sarvam_voice.tasks import TaskStore, now


def test_parallel_voice_subagents_communicate_and_complete():
    bus = VoiceEventBus(speech=None)
    q, unsub = bus.subscribe()

    def scholar(task: str) -> str:
        time.sleep(0.05)
        return f"Found in Robbins Page 2: {task}"

    def chrome(task: str) -> str:
        time.sleep(0.05)
        return f"Filled Chrome tab: {task}"

    swarm = SubagentSwarm(bus, runners={"scholar": scholar, "chrome": chrome})
    try:
        jobs = swarm.dispatch_parallel([
            {"agent": "scholar", "task": "Explain Nephrotic Syndrome"},
            {"agent": "chrome", "task": "Fill fellowship application Tab 1"},
        ])
        assert len(jobs) == 2
        done = swarm.wait_all([j["job_id"] for j in jobs], timeout=5.0)
        assert all(j["status"] == "done" for j in done)
        assert any("Page 2" in j["result"] for j in done)
        assert any("Chrome tab" in j["result"] for j in done)

        events = []
        while not q.empty():
            events.append(q.get_nowait())
        kinds = [e["type"] for e in events]
        assert "agent_dispatch" in kinds
        assert kinds.count("agent_done") == 2
        agents_spoken = {e["from_agent"] for e in events if e["type"] == "agent_done"}
        assert agents_spoken == {"scholar", "chrome"}
        # Distinct voice pitch/rate profiles per agent
        pitches = {e["from_agent"]: e["pitch"] for e in events if e["type"] == "agent_done"}
        assert pitches["scholar"] != pitches["chrome"]
    finally:
        unsub()
        swarm.close()


def test_reminder_watcher_proactively_speaks_due_reminder_once(tmp_path):
    store = TaskStore(tmp_path / "tasks.db")
    store.add_reminder("Revise Pathology Page 142", now() - timedelta(minutes=1))
    bus = VoiceEventBus(speech=None)
    watcher = ReminderWatcher(store, bus, interval_s=60.0)

    fired_first = watcher.check_once()
    assert len(fired_first) == 1
    assert fired_first[0]["type"] == "reminder_due"
    assert "Revise Pathology Page 142" in fired_first[0]["text"]
    assert fired_first[0]["speak_local"] is True

    # Does not fire twice
    assert watcher.check_once() == []
