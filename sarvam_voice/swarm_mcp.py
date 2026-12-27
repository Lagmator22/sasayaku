"""MCP tool bridge for the multi-agent voice swarm (`python -m sarvam_voice.swarm_mcp`).

Never receives `SARVAM_API_KEY`: forwards parallel subagent dispatches to the
local Sasayaku voice server (`/api/swarm/run`), which runs specialist subagents
(`scholar`, `chrome`, `planner`) concurrently and streams their spoken updates.
"""
from __future__ import annotations

import os

import httpx
from fastmcp import FastMCP

mcp = FastMCP("swarm")


@mcp.tool
def dispatch_subagents(tasks: list[dict[str, str]]) -> str:
    """Delegate one or more tasks to specialist voice subagents in parallel.

    Each item in `tasks` must be `{"agent": "scholar"|"chrome"|"planner", "task": "..."}`:
    - `scholar`: search indexed PDF textbooks with exact page numbers and explain book diagrams.
    - `chrome`: open multiple Chrome tabs, fill forms/applications/bills in parallel (with safety checks).
    - `planner`: save to-dos, set reminders, draft and translate WhatsApp messages.

    Subagents run in parallel in the background and automatically speak back when finished.
    """
    if not tasks:
        return "Error: provide at least one {agent, task} entry."
    server = os.environ.get("SARVAM_VOICE_SERVER", "http://127.0.0.1:8791")
    try:
        r = httpx.post(
            f"{server}/api/swarm/run",
            json={"tasks": tasks},
            headers={"X-Voice-Agent": "1"},
            timeout=30,
        )
    except httpx.HTTPError as exc:
        return f"Error: could not reach voice swarm server ({type(exc).__name__})."
    if r.status_code != 200:
        return f"Error: swarm dispatch failed ({r.status_code}): {r.text[:200]}"
    jobs = r.json().get("jobs") or []
    lines = [f"- [{j['job_id']}] {j['agent']}: {j['task']}" for j in jobs]
    return (
        f"Started {len(jobs)} voice subagent(s) in parallel:\n"
        + "\n".join(lines)
        + "\nThey will speak back automatically as each task finishes."
    )


@mcp.tool
def list_subagent_jobs() -> str:
    """Check the status and results of active or completed background voice subagents."""
    server = os.environ.get("SARVAM_VOICE_SERVER", "http://127.0.0.1:8791")
    try:
        r = httpx.get(
            f"{server}/api/swarm/jobs",
            headers={"X-Voice-Agent": "1"},
            timeout=15,
        )
        r.raise_for_status()
    except httpx.HTTPError as exc:
        return f"Error: could not fetch subagent jobs ({type(exc).__name__})."
    jobs = r.json().get("jobs") or []
    if not jobs:
        return "No subagent jobs have been run yet."
    return "\n".join(
        f"[{j['job_id']}] {j['agent']} ({j['status']}): {j.get('result') or j.get('error') or j['task']}"
        for j in jobs
    )


if __name__ == "__main__":
    mcp.run(show_banner=False)
