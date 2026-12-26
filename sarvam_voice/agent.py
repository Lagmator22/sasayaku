"""One spoken turn: Saaras hears it, OVAT's agent answers, Bulbul says it."""
from __future__ import annotations

import base64
import time
from collections.abc import Iterator
from pathlib import Path

from ovat.agent.factory import build_agent
from ovat.config.workflow import load_workflow

from sarvam_voice.ledger import ROOT, Ledger, llm_cost
from sarvam_voice.speech import SarvamSpeech, SpeechError

# Room kept under the cap for one answer: far above what a turn really uses.
TURN_RESERVE_INR = 0.25


class VoiceAgent:
    def __init__(self, speech: SarvamSpeech, ledger: Ledger,
                 workflow: Path = ROOT / "workflow.yml", agent=None):
        self.speech = speech
        self.ledger = ledger
        self.config = load_workflow(str(workflow))
        self.agent = agent or build_agent(self.config)

    def reset(self) -> None:
        keep = 1 if self.config.agent.system_prompt else 0
        self.agent.session.replace(self.agent.session.snapshot()[:keep])

    def _answer(self, text: str) -> str:
        self.ledger.check(TURN_RESERVE_INR)
        before = len(self.agent.session.snapshot())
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
        yield {"type": "answer", "text": answer,
               "seconds": round(time.monotonic() - mark, 2)}

        mark = time.monotonic()
        spoken = self.speech.speak(answer, heard["language"])
        yield {"type": "audio", "wav": base64.b64encode(spoken["audio"]).decode(),
               "language": spoken["language"], "model": spoken["model"],
               "seconds": round(time.monotonic() - mark, 2),
               "cached": spoken["cached"]}
        yield {"type": "done", "seconds": round(time.monotonic() - started, 2),
               "spent": round(self.ledger.spent(), 2), "cap": self.ledger.cap}
