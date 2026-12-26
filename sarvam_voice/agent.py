"""One spoken turn: Saaras hears it, OVAT's agent acts, Bulbul answers."""
from __future__ import annotations

import base64
import sys
import time
from collections.abc import Iterator
from pathlib import Path

from ovat.agent.events import TOOL_ENDED
from ovat.agent.factory import build_agent, close_agent
from ovat.config.workflow import load_workflow

from sarvam_voice.ledger import ROOT, Ledger, llm_cost
from sarvam_voice.speech import SarvamSpeech, SpeechError, spoken_language
from sarvam_voice.tasks import TaskStore, now

# Room kept under the cap for one answer: far above what a turn really uses.
TURN_RESERVE_INR = 0.50

# Said before a due reminder. Other languages get the reminder alone.
REMINDER_INTRO = {"hi-IN": "याद दिला रही हूँ: ", "en-IN": "Reminder: "}

CLOCK = "Current time in India: "


def with_clock(prompt: str) -> str:
    """The instructions, ending with the time, which reminders depend on."""
    return (prompt.split(f"\n\n{CLOCK}")[0]
            + f"\n\n{CLOCK}{now().strftime('%A %Y-%m-%d %H:%M')}")


class VoiceAgent:
    def __init__(self, speech: SarvamSpeech, ledger: Ledger,
                 workflow: Path = ROOT / "workflow.yml",
                 store: TaskStore | None = None):
        self.speech = speech
        self.ledger = ledger
        self.config = load_workflow(str(workflow))
        self.store = store or TaskStore()
        for tool in self.config.tools:
            if tool.type == "mcp_stdio" and tool.command[0] == "python":
                tool.command[0] = sys.executable
                tool.env = {**(tool.env or {}),
                            "VOICE_TASKS_DB": self.store.path}
        self.agent = build_agent(self.config)
        self._used: list[str] = []
        self.agent.events.subscribe(self._note_tool)

    def _note_tool(self, event) -> None:
        if event.type == TOOL_ENDED and event.data.get("status") == "ok":
            self._used.append(event.data["name"])

    def close(self) -> None:
        close_agent(self.agent)

    def reset(self) -> None:
        keep = 1 if self.config.agent.system_prompt else 0
        self.agent.session.replace(self.agent.session.snapshot()[:keep])

    def _answer(self, text: str) -> str:
        self.ledger.check(TURN_RESERVE_INR)
        before = len(self.agent.session.snapshot())
        self._used.clear()
        first = self.agent.session.messages[0]
        first["content"] = with_clock(first["content"])
        try:
            answer = self.agent.run(text)
        except Exception:
            self.agent.session.truncate(before)   # no half-finished turn
            raise
        finally:
            model = self.config.model.name
            for turn in self.agent.last_trace.get("turns", ()):
                sent = turn.get("prompt_tokens") or 0
                got = turn.get("completion_tokens") or 0
                self.ledger.record(f"LLM ({model})", f"{sent} in / {got} out",
                                   llm_cost(model, sent, got))
        if self.agent.last_trace["totals"].get("failed"):
            self.agent.session.truncate(before)
            raise SpeechError(answer.removeprefix("Error: "))
        return answer.strip()

    def turn(self, audio: bytes) -> Iterator[dict]:
        """Events for the page, each sent as soon as it is ready."""
        started = time.monotonic()
        heard = self.speech.transcribe(audio)
        stt_s = time.monotonic() - started
        yield {"type": "heard", "text": heard["text"],
               "language": heard["language"], "seconds": round(stt_s, 2),
               "cached": heard["cached"]}
        if not heard["text"]:
            yield {"type": "error", "message": "I did not hear any words."}
            return

        mark = time.monotonic()
        answer = self._answer(heard["text"])
        yield {"type": "answer", "text": answer, "tools": list(self._used),
               "seconds": round(time.monotonic() - mark, 2)}

        mark = time.monotonic()
        spoken = self.speech.speak(answer, heard["language"])
        yield {"type": "audio", "wav": base64.b64encode(spoken["audio"]).decode(),
               "language": spoken["language"], "model": spoken["model"],
               "seconds": round(time.monotonic() - mark, 2),
               "cached": spoken["cached"]}
        yield {"type": "done", "seconds": round(time.monotonic() - started, 2),
               "spent": round(self.ledger.spent(), 2), "cap": self.ledger.cap}

    def remind(self, reminder_id: int) -> dict | None:
        """A due reminder, spoken. None if it was already given."""
        reminder = self.store.take(reminder_id)
        if reminder is None:
            return None
        spoken = {"text": reminder["text"]}
        try:
            intro = REMINDER_INTRO.get(spoken_language(reminder["text"], None), "")
            audio = self.speech.speak(intro + reminder["text"])["audio"]
            spoken["wav"] = base64.b64encode(audio).decode()
        except (SpeechError, RuntimeError) as exc:
            spoken["problem"] = str(exc)    # still shown on the page
        return spoken
