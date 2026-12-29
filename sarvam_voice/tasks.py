"""To-dos, reminders and message drafts: a local store and its MCP tools.

`python -m sarvam_voice.tasks` is the MCP server OVAT starts (workflow.yml).
Everything stays in one SQLite file on this machine. Nothing here sends a
message or uses the network.
"""
from __future__ import annotations

import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastmcp import FastMCP

IST = timezone(timedelta(hours=5, minutes=30))
WHEN = "%Y-%m-%d %H:%M"
DB = Path(__file__).resolve().parent.parent / "tasks.db"

PRIORITY_LEVELS = {
    "urgent": 30,
    "critical": 30,
    "p0": 30,
    "high": 20,
    "p1": 20,
    "medium": 10,
    "normal": 10,
    "p2": 10,
    "low": 0,
    "p3": 0,
}

mcp = FastMCP("tasks")


def now() -> datetime:
    return datetime.now(IST)


def _priority_rank(level: str | int | None) -> int:
    if isinstance(level, int):
        return max(0, min(100, level))
    s = str(level or "normal").strip().lower()
    if s.isdigit():
        return max(0, min(100, int(s)))
    return PRIORITY_LEVELS.get(s, 10)


def _priority_label(rank: int) -> str:
    if rank >= 25:
        return "urgent"
    if rank >= 15:
        return "high"
    if rank >= 5:
        return "normal"
    return "low"


class TaskStore:
    def __init__(self, path: Path | str | None = None):
        self.path = str(path or os.environ.get("VOICE_TASKS_DB") or DB)
        with closing(self._open()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS todos (id INTEGER PRIMARY KEY,
                    text TEXT NOT NULL, done INTEGER NOT NULL DEFAULT 0,
                    priority INTEGER NOT NULL DEFAULT 10);
                CREATE TABLE IF NOT EXISTS reminders (id INTEGER PRIMARY KEY,
                    text TEXT NOT NULL, due TEXT NOT NULL,
                    fired INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS drafts (id INTEGER PRIMARY KEY,
                    recipient TEXT NOT NULL, text TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY,
                    key TEXT NOT NULL UNIQUE,
                    category TEXT NOT NULL DEFAULT 'profile',
                    content TEXT NOT NULL,
                    updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS pending_actions (id INTEGER PRIMARY KEY,
                    kind TEXT NOT NULL,
                    target_id INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    before_json TEXT NOT NULL DEFAULT '{}',
                    after_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL);""")
            cols = {r["name"] for r in db.execute("PRAGMA table_info(todos)").fetchall()}
            if "priority" not in cols:
                db.execute("ALTER TABLE todos ADD COLUMN priority INTEGER NOT NULL DEFAULT 10")
            if "created_at" not in cols:
                db.execute("ALTER TABLE todos ADD COLUMN created_at TEXT NOT NULL DEFAULT ''")
            if "place" not in cols:      # moved by hand; 0: by its priority
                db.execute("ALTER TABLE todos ADD COLUMN place INTEGER NOT NULL DEFAULT 0")
            rcols = {r["name"] for r in db.execute("PRAGMA table_info(reminders)").fetchall()}
            if "created_at" not in rcols:
                db.execute("ALTER TABLE reminders ADD COLUMN created_at TEXT NOT NULL DEFAULT ''")
            if "priority" not in rcols:
                db.execute("ALTER TABLE reminders ADD COLUMN priority INTEGER NOT NULL DEFAULT 10")
            if "done" not in rcols:
                # Until now "was spoken" also meant "is done".
                db.execute("ALTER TABLE reminders ADD COLUMN done INTEGER NOT NULL DEFAULT 0")
                db.execute("UPDATE reminders SET done = fired")
            dcols = {r["name"] for r in db.execute("PRAGMA table_info(drafts)").fetchall()}
            if "created_at" not in dcols:
                db.execute("ALTER TABLE drafts ADD COLUMN created_at TEXT NOT NULL DEFAULT ''")

    def _open(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def _all(self, sql: str, *args) -> list[dict]:
        with closing(self._open()) as db:
            return [dict(row) for row in db.execute(sql, args)]

    def _write(self, sql: str, *args) -> sqlite3.Cursor:
        with closing(self._open()) as db, db:
            return db.execute(sql, args)

    def add_todo(self, text: str, priority: str | int = "normal") -> int:
        rank = _priority_rank(priority)
        ts = now().strftime(WHEN)
        return self._write(
            "INSERT INTO todos (text, priority, created_at) VALUES (?, ?, ?)",
            text, rank, ts,
        ).lastrowid

    def set_todo_priority(self, todo_id: int, priority: str | int) -> bool:
        rank = _priority_rank(priority)
        return self._write("UPDATE todos SET priority = ? WHERE id = ?", rank, todo_id).rowcount == 1

    def set_done(self, todo_id: int, done: bool = True) -> bool:
        return self._write("UPDATE todos SET done = ? WHERE id = ?",
                           int(done), todo_id).rowcount == 1

    def edit_todo(self, todo_id: int, text: str | None = None,
                  priority: str | int | None = None) -> bool:
        sets: list[str] = []
        vals: list = []
        if text is not None:
            clean = text.strip()
            if not clean:
                return False
            sets.append("text = ?")
            vals.append(clean)
        if priority is not None:
            sets.append("priority = ?")
            vals.append(_priority_rank(priority))
        if not sets:
            return False
        vals.append(todo_id)
        return self._write(f"UPDATE todos SET {', '.join(sets)} WHERE id = ?", *vals).rowcount == 1

    def get_todo(self, todo_id: int) -> dict | None:
        rows = self._all("SELECT * FROM todos WHERE id = ?", todo_id)
        return rows[0] if rows else None

    def get_reminder(self, reminder_id: int) -> dict | None:
        rows = self._all("SELECT * FROM reminders WHERE id = ?", reminder_id)
        return rows[0] if rows else None

    def get_draft(self, draft_id: int) -> dict | None:
        rows = self._all("SELECT * FROM drafts WHERE id = ?", draft_id)
        return rows[0] if rows else None

    def edit_reminder(self, reminder_id: int, text: str | None = None,
                      due: datetime | str | None = None,
                      priority: str | int | None = None) -> bool:
        sets: list[str] = []
        vals: list = []
        if text is not None:
            clean = text.strip()
            if not clean:
                return False
            sets.append("text = ?")
            vals.append(clean)
        if due is not None:
            due_str = due.strftime(WHEN) if isinstance(due, datetime) else str(due).strip()
            if not due_str:
                return False
            # Validate format
            datetime.strptime(due_str, WHEN)
            sets.append("due = ?")
            vals.append(due_str)
            sets.append("fired = 0, done = 0")
        if priority is not None:
            sets.append("priority = ?")
            vals.append(_priority_rank(priority))
        if not sets:
            return False
        vals.append(reminder_id)
        return self._write(f"UPDATE reminders SET {', '.join(sets)} WHERE id = ?", *vals).rowcount == 1

    def set_reminder_priority(self, reminder_id: int, priority: str | int) -> bool:
        return self._write("UPDATE reminders SET priority = ? WHERE id = ?",
                           _priority_rank(priority), reminder_id).rowcount == 1

    def edit_draft(self, draft_id: int, recipient: str | None = None,
                   text: str | None = None) -> bool:
        sets: list[str] = []
        vals: list = []
        if recipient is not None:
            r = recipient.strip()
            if not r:
                return False
            sets.append("recipient = ?")
            vals.append(r)
        if text is not None:
            t = text.strip()
            if not t:
                return False
            sets.append("text = ?")
            vals.append(t)
        if not sets:
            return False
        vals.append(draft_id)
        return self._write(f"UPDATE drafts SET {', '.join(sets)} WHERE id = ?", *vals).rowcount == 1

    # --- Pending Confirmation Queue for Voice-Triggered Edits / Deletions ---
    def queue_pending_action(self, kind: str, target_id: int, summary: str,
                             before: dict, after: dict) -> dict:
        import json as _json
        ts = now().strftime(WHEN)
        cur = self._write(
            "INSERT INTO pending_actions (kind, target_id, summary, before_json, after_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            kind, int(target_id), summary.strip(),
            _json.dumps(before, ensure_ascii=False),
            _json.dumps(after, ensure_ascii=False),
            ts,
        )
        return self.get_pending_action(cur.lastrowid)

    def get_pending_action(self, action_id: int) -> dict | None:
        import json as _json
        rows = self._all("SELECT * FROM pending_actions WHERE id = ?", int(action_id))
        if not rows:
            return None
        r = rows[0]
        return {
            "id": r["id"], "kind": r["kind"], "target_id": r["target_id"],
            "summary": r["summary"],
            "before": _json.loads(r["before_json"] or "{}"),
            "after": _json.loads(r["after_json"] or "{}"),
            "created_at": r["created_at"],
        }

    def pending_actions(self) -> list[dict]:
        import json as _json
        rows = self._all("SELECT * FROM pending_actions ORDER BY id DESC LIMIT 10")
        return [
            {
                "id": r["id"], "kind": r["kind"], "target_id": r["target_id"],
                "summary": r["summary"],
                "before": _json.loads(r["before_json"] or "{}"),
                "after": _json.loads(r["after_json"] or "{}"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def cancel_pending_action(self, action_id: int) -> bool:
        return self._write("DELETE FROM pending_actions WHERE id = ?", int(action_id)).rowcount == 1

    def confirm_pending_action(self, action_id: int) -> dict | None:
        act = self.get_pending_action(action_id)
        if not act:
            return None
        kind = act["kind"]
        tid = int(act["target_id"])
        after = act["after"]
        ok = False
        if kind == "edit_reminder":
            ok = self.edit_reminder(tid, text=after.get("text"), due=after.get("due"), priority=after.get("priority"))
        elif kind == "delete_reminder":
            ok = self.delete_reminder(tid)
        elif kind == "edit_todo":
            ok = self.edit_todo(tid, text=after.get("text"), priority=after.get("priority"))
        elif kind == "delete_todo":
            ok = self.delete_todo(tid)
        self._write("DELETE FROM pending_actions WHERE id = ?", int(action_id))
        return {"ok": ok, "action": act}

    def delete_todo(self, todo_id: int) -> bool:
        return self._write("DELETE FROM todos WHERE id = ?", todo_id).rowcount == 1

    def move_todo(self, todo_id: int, direction: str) -> bool:
        """Move a to-do one place up or down. Its priority stays what it is."""
        rows = self.todos()
        idx = next((i for i, r in enumerate(rows) if r["id"] == todo_id), None)
        if idx is None:
            return False
        step = -1 if direction == "up" else 1
        target = idx + step
        if not (0 <= target < len(rows)):
            return True
        if rows[idx]["done"] != rows[target]["done"]:
            return True
        rows[idx], rows[target] = rows[target], rows[idx]
        with closing(self._open()) as db, db:
            for place, row in enumerate(rows, 1):
                db.execute("UPDATE todos SET place = ? WHERE id = ?", (place, row["id"]))
        return True

    def set_reminder_done(self, reminder_id: int, done: bool = True) -> bool:
        """Ticked by a person. A ticked reminder is never spoken; an unticked
        one is spoken only if its time is still to come."""
        if done:
            return self._write("UPDATE reminders SET done = 1 WHERE id = ?",
                               reminder_id).rowcount == 1
        return self._write(
            "UPDATE reminders SET done = 0, fired = (due <= ?) WHERE id = ?",
            now().strftime(WHEN), reminder_id).rowcount == 1

    def delete_reminder(self, reminder_id: int) -> bool:
        return self._write("DELETE FROM reminders WHERE id = ?", reminder_id).rowcount == 1

    def delete_draft(self, draft_id: int) -> bool:
        return self._write("DELETE FROM drafts WHERE id = ?", draft_id).rowcount == 1

    def todos(self) -> list[dict]:
        return self._all("SELECT * FROM todos ORDER BY done, place, priority DESC, id")

    def add_reminder(self, text: str, due: datetime, priority: str | int = "normal") -> int:
        """Its id. The model sometimes asks twice; that is one reminder."""
        at = due.strftime(WHEN)
        for r in self.reminders():
            if (r["text"], r["due"]) == (text, at):
                return r["id"]
        ts = now().strftime(WHEN)
        return self._write(
            "INSERT INTO reminders (text, due, created_at, priority) VALUES (?, ?, ?, ?)",
            text, at, ts, _priority_rank(priority),
        ).lastrowid

    def reminders(self, include_done: bool = False) -> list[dict]:
        if include_done:
            return self._all("SELECT * FROM reminders ORDER BY done, due, priority DESC")
        return self._all("SELECT * FROM reminders WHERE done = 0 AND fired = 0 "
                         "ORDER BY due, priority DESC")

    def due(self) -> list[dict]:
        return [r for r in self.reminders() if r["due"] <= now().strftime(WHEN)]

    def take(self, reminder_id: int) -> dict | None:
        """The reminder, once: a second caller gets None."""
        if not self._write("UPDATE reminders SET fired = 1 WHERE id = ? "
                           "AND fired = 0 AND done = 0", reminder_id).rowcount:
            return None
        return self._all("SELECT * FROM reminders WHERE id = ?", reminder_id)[0]

    def add_draft(self, recipient: str, text: str) -> int:
        ts = now().strftime(WHEN)
        return self._write(
            "INSERT INTO drafts (recipient, text, created_at) VALUES (?, ?, ?)",
            recipient, text, ts,
        ).lastrowid

    def drafts(self) -> list[dict]:
        return self._all("SELECT * FROM drafts ORDER BY id DESC LIMIT 20")

    # --- Persistent User Identity, Preferences & Workflow Memory ---
    def save_memory(self, key: str, content: str, category: str = "profile") -> dict:
        """Deduplicated upsert of a lasting user fact, preference, or instruction.
        Never errors on repeated keys and skips duplicate content gracefully."""
        clean_content = " ".join((content or "").strip().split())[:400]
        if not clean_content:
            raise ValueError("Memory content cannot be empty.")
        norm_key = re.sub(r"[^a-z0-9_]+", "_", (key or "").strip().lower()).strip("_")[:64]
        if not norm_key:
            norm_key = re.sub(r"[^a-z0-9_]+", "_", clean_content.lower()[:32]).strip("_") or "note"
        norm_cat = re.sub(r"[^a-z0-9_-]+", "", (category or "profile").strip().lower())[:24] or "profile"
        ts = now().strftime(WHEN)

        # Deduplicate identical content already saved under another key
        existing = self.memories()
        low_c = clean_content.lower()
        for row in existing:
            if row["key"] == norm_key and row["content"].lower() == low_c:
                return {**row, "status": "unchanged"}
            if row["content"].lower() == low_c:
                return {**row, "status": "already_saved"}

        with closing(self._open()) as db, db:
            db.execute(
                """INSERT INTO memories (key, category, content, updated_at)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(key) DO UPDATE SET
                     category = excluded.category,
                     content = excluded.content,
                     updated_at = excluded.updated_at""",
                (norm_key, norm_cat, clean_content, ts),
            )
            row = dict(db.execute("SELECT * FROM memories WHERE key = ?", (norm_key,)).fetchone())
            row["status"] = "saved"
            return row

    def memories(self, limit: int = 40) -> list[dict]:
        return self._all("SELECT * FROM memories ORDER BY updated_at DESC, id DESC LIMIT ?", int(limit))

    def delete_memory(self, key_or_id: str | int) -> bool:
        val = str(key_or_id or "").strip()
        if not val:
            return False
        if val.isdecimal():
            if self._write("DELETE FROM memories WHERE id = ?", int(val)).rowcount == 1:
                return True
        norm_key = re.sub(r"[^a-z0-9_]+", "_", val.lower()).strip("_")
        return self._write("DELETE FROM memories WHERE key = ?", norm_key).rowcount == 1

    def memory_prompt_block(self, limit: int = 30) -> str:
        rows = self.memories(limit=limit)
        if not rows:
            return ""
        lines = [f"- [{r['category']}] {r['key']}: {r['content']}" for r in rows]
        return "\n".join(lines)

    def snapshot(self) -> dict:
        return {"todos": self.todos(), "reminders": self.reminders(include_done=True),
                "drafts": self.drafts(), "memories": self.memories(),
                "pending_actions": self.pending_actions(),
                "due": [r["id"] for r in self.due()]}


@mcp.tool
def add_todos(items: list[str], priority: str = "normal") -> str:
    """Save one or more to-dos with optional priority ('urgent', 'high', 'normal', 'low').
    Split a spoken note into separate short items in the user's language."""
    items = [i.strip() for i in items if i.strip()]
    if not items:
        return "Error: there is no to-do to save."
    store = TaskStore()
    rank = _priority_rank(priority)
    lbl = _priority_label(rank)
    return "Saved: " + "; ".join(f"[{store.add_todo(i, priority=rank)}] ({lbl}) {i}" for i in items)


@mcp.tool
def list_tasks() -> str:
    """List all to-dos (with ids and priorities) and reminders (with ids).
    Do not read out finished ones unless the user asks for them."""
    store = TaskStore()
    lines = [
        f"[todo #{t['id']}] {'done' if t['done'] else 'open'} ({_priority_label(int(t.get('priority') or 0))}): {t['text']}"
        for t in store.todos()
    ]
    lines += [
        f"[reminder #{r['id']}] {'done' if r['done'] else 'already said, not done' if r['fired'] else 'upcoming'} "
        f"({_priority_label(int(r['priority']))}) at {r['due']}: {r['text']}"
        for r in store.reminders(include_done=True)
    ]
    return "\n".join(lines) or "Nothing is saved yet."


@mcp.tool
def complete_todo(todo_id: int, done: bool = True) -> str:
    """Mark a to-do as done (done=True) or untick/reopen it (done=False). Get its id from list_tasks first."""
    if TaskStore().set_done(todo_id, done=done):
        return f"To-do {todo_id} is {'done' if done else 'reopened'}."
    return f"Error: there is no to-do {todo_id}. Call list_tasks for the ids."


def _notify_pending(action: dict) -> None:
    """Push a real-time confirmation popup event to the browser via the voice server."""
    import httpx
    server = os.environ.get("SARVAM_VOICE_SERVER", "http://127.0.0.1:8791")
    try:
        httpx.post(
            f"{server}/api/tasks/pending/notify",
            json={"action": action},
            headers={"X-Voice-Agent": "1"},
            timeout=3.0,
        )
    except Exception:
        pass


@mcp.tool
def edit_todo(todo_id: int, text: str, priority: str = "", confirmed: bool = False) -> str:
    """Rename or update an existing to-do by id. Unless confirmed=True, queues a
    confirmation popup on screen so the user can approve the exact change."""
    store = TaskStore()
    cur = store.get_todo(todo_id)
    if not cur:
        return f"Error: there is no to-do {todo_id}. Call list_tasks first."
    clean = text.strip()
    if not clean:
        return "Error: new to-do text cannot be empty."
    if not confirmed:
        after = {"text": clean}
        if priority.strip():
            after["priority"] = priority.strip()
        act = store.queue_pending_action(
            "edit_todo", todo_id,
            f"Update to-do #{todo_id}: '{cur['text']}' -> '{clean}'",
            before={"text": cur["text"], "priority": _priority_label(int(cur["priority"]))},
            after=after,
        )
        _notify_pending(act)
        return (
            f"Confirmation popup opened on screen (action #{act['id']}) to change to-do #{todo_id} "
            f"from '{cur['text']}' to '{clean}'. Ask the user to tap Confirm or confirm verbally."
        )
    if store.edit_todo(todo_id, clean, priority=priority.strip() or None):
        return f"Updated to-do {todo_id}: {clean}"
    return f"Error: could not update to-do {todo_id}."


@mcp.tool
def delete_todo(todo_id: int, confirmed: bool = False) -> str:
    """Delete a to-do by id. Unless confirmed=True, opens a confirmation popup
    on screen first so the user can approve the deletion."""
    store = TaskStore()
    cur = store.get_todo(todo_id)
    if not cur:
        return f"Error: there is no to-do {todo_id}. Call list_tasks for the ids."
    if not confirmed:
        act = store.queue_pending_action(
            "delete_todo", todo_id,
            f"Delete to-do #{todo_id}: '{cur['text']}'",
            before={"text": cur["text"]},
            after={},
        )
        _notify_pending(act)
        return (
            f"Confirmation popup opened on screen (action #{act['id']}) to delete to-do #{todo_id} "
            f"('{cur['text']}'). Ask the user to tap Confirm or confirm verbally."
        )
    if store.delete_todo(todo_id):
        return f"Deleted to-do {todo_id}."
    return f"Error: there is no to-do {todo_id}."


@mcp.tool
def set_todo_priority(todo_id: int, priority: str) -> str:
    """Assign a priority to a to-do ('urgent', 'high', 'normal', 'low', or 'up'/'down' to move rank)."""
    store = TaskStore()
    p = (priority or "").strip().lower()
    if p in ("up", "down"):
        if store.move_todo(todo_id, p):
            return f"Moved to-do {todo_id} {p}."
        return f"Error: there is no to-do {todo_id}."
    rank = _priority_rank(p)
    if store.set_todo_priority(todo_id, rank):
        return f"Set to-do {todo_id} priority to {_priority_label(rank)}."
    return f"Error: there is no to-do {todo_id}. Call list_tasks for the ids."


@mcp.tool
def set_reminder(text: str, when: str, priority: str = "normal") -> str:
    """Set a reminder with optional priority ('urgent', 'high', 'normal', 'low').
    `when` is India time as YYYY-MM-DD HH:MM (24 hour); work it out from the
    current time given with the user's message."""
    try:
        due = datetime.strptime(when.strip(), WHEN).replace(tzinfo=IST)
    except ValueError:
        return "Error: `when` must look like 2026-12-31 18:30."
    if due <= now():
        return (f"Error: {when} has passed. It is {now().strftime(WHEN)} now; "
                f"ask the user if the time is unclear.")
    rank = _priority_rank(priority)
    rid = TaskStore().add_reminder(text.strip(), due, priority=rank)
    return f"Reminder #{rid} ({_priority_label(rank)}) set for {due.strftime('%A %d %B %Y, %H:%M')}: {text}"


@mcp.tool
def complete_reminder(reminder_id: int, done: bool = True) -> str:
    """Tick a reminder as done, or untick it with done=False. A done reminder
    is not spoken. Get its id from list_tasks first."""
    if TaskStore().set_reminder_done(reminder_id, done=done):
        return f"Reminder {reminder_id} is {'done' if done else 'open again'}."
    return f"Error: there is no reminder {reminder_id}. Call list_tasks for the ids."


@mcp.tool
def edit_reminder(reminder_id: int, text: str = "", when: str = "", priority: str = "", confirmed: bool = False) -> str:
    """Edit an existing reminder's text, time (`when` as YYYY-MM-DD HH:MM IST),
    and/or priority ('urgent', 'high', 'normal', 'low'). Unless confirmed=True,
    opens a confirmation popup on screen showing the exact Before -> After change."""
    store = TaskStore()
    cur = store.get_reminder(reminder_id)
    if not cur:
        return f"Error: there is no reminder #{reminder_id}. Call list_tasks first."
    new_text = text.strip() or cur["text"]
    new_when = when.strip() or cur["due"]
    cur_prio = _priority_label(int(cur["priority"]))
    new_prio = _priority_label(_priority_rank(priority)) if priority.strip() else cur_prio
    try:
        due = datetime.strptime(new_when, WHEN).replace(tzinfo=IST)
    except ValueError:
        return "Error: `when` must look like 2026-12-31 18:30."
    if not confirmed:
        act = store.queue_pending_action(
            "edit_reminder", reminder_id,
            f"Edit reminder #{reminder_id}: '{cur['text']}' ({cur['due']}, {cur_prio}) -> '{new_text}' ({new_when}, {new_prio})",
            before={"text": cur["text"], "due": cur["due"], "priority": cur_prio},
            after={"text": new_text, "due": new_when, "priority": new_prio},
        )
        _notify_pending(act)
        return (
            f"Confirmation popup opened on screen (action #{act['id']}) to edit reminder #{reminder_id} "
            f"from '{cur['text']}' at {cur['due']} ({cur_prio}) to '{new_text}' at {new_when} ({new_prio}). "
            "Ask the user to tap Confirm or confirm verbally."
        )
    if store.edit_reminder(reminder_id, text=new_text, due=due, priority=new_prio):
        return f"Updated reminder #{reminder_id} ({new_prio}) for {due.strftime('%A %d %B %Y, %H:%M')}: {new_text}"
    return f"Error: could not update reminder #{reminder_id}."


@mcp.tool
def delete_reminder(reminder_id: int, confirmed: bool = False) -> str:
    """Delete an upcoming reminder by its id. Unless confirmed=True, opens a
    confirmation popup on screen first so the user can approve the deletion."""
    store = TaskStore()
    cur = store.get_reminder(reminder_id)
    if not cur:
        return f"Error: there is no reminder #{reminder_id}. Call list_tasks for the ids."
    if not confirmed:
        act = store.queue_pending_action(
            "delete_reminder", reminder_id,
            f"Delete reminder #{reminder_id}: '{cur['text']}' ({cur['due']})",
            before={"text": cur["text"], "due": cur["due"]},
            after={},
        )
        _notify_pending(act)
        return (
            f"Confirmation popup opened on screen (action #{act['id']}) to delete reminder #{reminder_id} "
            f"('{cur['text']}' at {cur['due']}). Ask the user to tap Confirm or confirm verbally."
        )
    if store.delete_reminder(reminder_id):
        return f"Deleted reminder #{reminder_id}."
    return f"Error: there is no reminder #{reminder_id}."


@mcp.tool
def save_memory(key: str, content: str, category: str = "profile") -> str:
    """Save or update a lasting memory about the user (identity, role, city,
    preferences, family/contacts, recurring routines, or preferred tools/workflows).
    Updates cleanly by `key` without duplicates. Call ONLY when the user shares
    meaningful lasting context or explicitly asks you to remember something —
    never save one-off searches or transient chatter."""
    try:
        res = TaskStore().save_memory(key, content, category=category)
        if res["status"] in ("unchanged", "already_saved"):
            return f"Already remembered ({res['key']}): {res['content']}"
        return f"Saved to memory [{res['category']}] {res['key']}: {res['content']}"
    except Exception as exc:
        return f"Error saving memory: {exc}"


@mcp.tool
def list_memories() -> str:
    """List all saved long-term user memories (identity, preferences, instructions)."""
    rows = TaskStore().memories()
    if not rows:
        return "No memories saved yet."
    return "\n".join(f"[#{r['id']} {r['category']}] {r['key']}: {r['content']}" for r in rows)


@mcp.tool
def delete_memory(key_or_id: str) -> str:
    """Delete a saved memory by its key or numeric id."""
    if TaskStore().delete_memory(key_or_id):
        return f"Removed memory '{key_or_id}'."
    return f"Memory '{key_or_id}' not found. Call list_memories to inspect keys."


@mcp.tool
def draft_message(recipient: str, text: str, target_language: str = "") -> str:
    """Write a message for the user to check and send themselves. If the user
    asks to write or send the message in a specific language (for example,
    'send this to Priya in Tamil'), pass `target_language` (such as 'Tamil' or
    'ta-IN') so it is translated with Sarvam Translate. Otherwise use Hindi in
    Devanagari unless they ask for another language. This does not send."""
    if not text.strip():
        return "Error: the message is empty."
    final, note = text.strip(), ""
    if target_language.strip():
        from sarvam_voice.speech import spoken_language
        from sarvam_voice.translate import TranslateError, normalize_language
        try:
            wanted = normalize_language(target_language)
            if spoken_language(final, wanted) != wanted:
                final = _translated(final, wanted)
                note = f" ({wanted})"
        except TranslateError as exc:
            # Still worth keeping: offline there is nobody to translate it.
            note = f" (NOT translated: {exc} Tell the user.)"
    TaskStore().add_draft(recipient.strip(), final)
    return f"Draft for {recipient}{note} is on the screen, not sent: {final}"


def _translated(text: str, language: str) -> str:
    """Asks the voice server, which has the key that this process never gets."""
    import httpx

    from sarvam_voice.translate import TranslateError
    server = os.environ.get("SARVAM_VOICE_SERVER", "http://127.0.0.1:8791")
    try:
        r = httpx.post(f"{server}/api/translate", timeout=30,
                       json={"text": text, "target_language": language},
                       headers={"X-Voice-Agent": "1"})
    except httpx.HTTPError as exc:
        raise TranslateError("Sarvam Translate cannot be reached.") from exc
    if r.status_code != 200:
        raise TranslateError("Sarvam Translate is not available.")
    return r.json()["translated_text"]


@mcp.tool
def read_bill(image_path: str = "latest", language: str = "en-IN") -> str:
    """Read a photo or PDF of a bill using Sarvam Document AI and extract the
    biller, amount, and due date. Pass 'latest' to read the most recently
    uploaded image or PDF. Never sets a reminder automatically: read the
    amount and due date back to the user and wait for them to confirm."""
    import httpx
    path_str = (image_path or "").strip()
    path: Path | None = None
    if not path_str or path_str.lower() == "latest":
        from sarvam_voice.books import BookLibrary
        latest = BookLibrary().latest_upload()
        if latest and Path(latest["path"]).is_file():
            path = Path(latest["path"])
    else:
        from sarvam_voice.sandbox import NOT_YOURS, may_read
        cand = Path(path_str).expanduser()
        if not may_read(cand):
            return NOT_YOURS
        if cand.is_file():
            path = cand
    if path is None or not path.is_file():
        return f"Error: file not found: {image_path}"
    server = os.environ.get("SARVAM_VOICE_SERVER", "http://127.0.0.1:8791")
    try:
        r = httpx.post(
            f"{server}/api/bill",
            content=path.read_bytes(),
            headers={
                "X-Voice-Agent": "1",
                "X-Bill-Filename": path.name,
                "X-Bill-Language": language,
            },
            timeout=120,
        )
    except httpx.HTTPError as exc:
        return f"Error: could not reach the voice server for Document AI ({type(exc).__name__})."
    if r.status_code != 200:
        return f"Error: Document AI failed ({r.status_code}): {r.text[:200]}"
    data = r.json()
    bill = data.get("bill") or {}
    return (
        f"Bill read: biller={bill.get('biller_name')}, "
        f"amount_inr={bill.get('amount_inr')}, due_date={bill.get('due_date')}. "
        f"Say these details back to the user and wait for their confirmation "
        f"before calling set_reminder."
    )


if __name__ == "__main__":
    mcp.run(show_banner=False)
