"""An OpenAI-compatible door to both Sarvam models, for OVAT on another machine.

`sarvam-105b` goes to Sarvam's API with the key that stays on this machine.
`sarvam-30b` runs here through OpenVINO and uses no network. A conversation
with a picture in it goes to a model on Sarvam's Token Factory that can see,
because neither of the two can.
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator

import httpx

from sarvam_voice.agent import (CLOCK, LOOK_IT_UP, NEUTRAL, THINK_MARK, TURN_RESERVE_INR,
                                with_clock)
from sarvam_voice.expression import HOW_TO_ACT, Cleaner, Script
from sarvam_voice.ledger import ROOT, Ledger, llm_cost
from sarvam_voice.local_speech import ModeState

CLOUD, LOCAL = "sarvam-105b", "sarvam-30b"
EYES = "gemma4"
API = "https://api.sarvam.ai/v2/chat/completions"
LOCAL_MODEL = ROOT / "models" / "sarvam-30b-int4-ov"
PASSED_ON = ("messages", "tools", "tool_choice", "max_tokens", "temperature", "reasoning_effort")


class GatewayError(RuntimeError):
    pass


def has_picture(messages: list[dict]) -> bool:
    return any(part.get("type") == "image_url" for m in messages
               if isinstance(m.get("content"), list) for part in m["content"])


def effort(messages: list[dict]) -> str:
    """How long the model may think before it answers, for a spoken turn.

    Thinking is on by default and cost a "how are you" four seconds of silence
    (measured 2026-12-29: first word after 1.7 to 5.3 s, and after 1.0 to 1.4 s
    without, with the same tools called)."""
    if f"{THINK_MARK}DEEP" in str(messages[0].get("content")):
        return "medium"
    asked = next((m for m in reversed(messages) if m.get("role") == "user"), {})
    question = str(asked.get("content") or "")
    # Without a moment's thought three of five "today's headlines" were made up
    # instead of looked up; with it none of five was, half a second later.
    return "low" if len(question) > 280 or LOOK_IT_UP in question else "none"


class Gateway:
    def __init__(self, api_key: str, ledger: Ledger, load_local=None,
                 client: httpx.Client | None = None,
                 script: Script | None = None,
                 mode: ModeState | None = None,
                 store=None, vault=None):
        self._key, self.ledger = api_key, ledger
        self.store = store              # whose memories go into the prompt
        self.vault = vault              # and which documents they have
        self._load_local = load_local or self._load
        self._local = None
        self.script = script            # set when the voice can act
        self.mode = mode                # shared online/offline state
        self._lock = threading.Lock()       # one local answer at a time
        self.client = client or httpx.Client(timeout=httpx.Timeout(300, connect=15))

    @staticmethod
    def _load():
        from sarvam_voice.local_llm import LocalSarvam
        return LocalSarvam(LOCAL_MODEL, "GPU")

    def models(self) -> list[str]:
        return [CLOUD] + ([LOCAL] if LOCAL_MODEL.is_dir() else [])

    def chat(self, body: dict) -> Iterator[bytes]:
        """The answer as server-sent events, for a request with stream on."""
        body = {**body, "messages": [dict(m) for m in body["messages"]]}
        if body["messages"] and body["messages"][0]["role"] == "system":
            first = body["messages"][0]
            # The voice agent has already added the role, the voice, the memory
            # and the reply language, and ends its prompt with the clock. Doing
            # it again would cut all of those off.
            if f"\n\n{CLOCK}" in (first["content"] or ""):
                body.setdefault("reasoning_effort", effort(body["messages"]))
            else:
                body.setdefault("reasoning_effort", "low")      # the terminal
                first["content"] = with_clock(
                    first["content"] or "",
                    memory_block="\n\n".join(filter(None, (
                        self.store.memory_prompt_block(),
                        self.vault() if self.vault else "")))
                    if self.store is not None else None)
        if body.get("model") == LOCAL:
            return self._here(body)
        if body.get("model") == CLOUD:
            if self.mode is not None and self.mode.offline:
                return self._here(body)
            return self._cloud_or_local(body, EYES if has_picture(body["messages"])
                                        else CLOUD)
        raise GatewayError(f"Unknown model. Use {CLOUD} or {LOCAL}.")

    def _cloud_or_local(self, body: dict, model: str) -> Iterator[bytes]:
        """Use Sarvam's cloud API; if unreachable before streaming begins,
        switch to offline mode and answer locally with Sarvam-30B."""
        sent_any = False
        try:
            for chunk in self._cloud(body, model):
                sent_any = True
                yield chunk
        except httpx.HTTPError as exc:
            if sent_any or self.mode is None:
                raise
            self.mode.mark_offline(f"Could not reach Sarvam ({type(exc).__name__}).")
            yield from self._here(body)

    def _cloud(self, body: dict, model: str) -> Iterator[bytes]:
        self.ledger.check(TURN_RESERVE_INR)
        messages = body["messages"]
        if (self.script is not None and messages[0]["role"] == "system"
                and NEUTRAL not in messages[0]["content"]):
            # A copy: if this call fails, the local model gets the original.
            messages = [{**messages[0], "content":
                         messages[0]["content"] + HOW_TO_ACT}, *messages[1:]]
            body = {**body, "messages": messages}
        cleaner = Cleaner()
        asked = {k: body[k] for k in PASSED_ON if body.get(k) is not None}
        if model != CLOUD:
            asked.pop("reasoning_effort", None)
        asked |= {"model": model, "stream": True,
                  "stream_options": {"include_usage": True}}
        with self.client.stream("POST", API, json=asked, headers={
                "Authorization": f"Bearer {self._key}"}) as reply:
            if reply.status_code != 200:
                reply.read()
                raise GatewayError(f"Sarvam returned {reply.status_code}: "
                                   f"{reply.text[:200]}")
            usage = None
            try:
                for line in reply.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    if '"usage"' in line:
                        usage = json.loads(line[5:]).get("usage") or usage
                    if self.script is not None:
                        line = self._cleaned(line, cleaner)
                        # Known at once: the first sentence is spoken while
                        # the rest is still being written.
                        self.script.writing(cleaner.marked)
                    yield line.encode() + b"\n\n"
            finally:
                if self.script is not None:
                    self.script.remember(cleaner.marked)
                if usage:
                    sent, got = usage["prompt_tokens"], usage["completion_tokens"]
                    self.ledger.record(f"LLM ({model})", f"{sent} in / {got} out",
                                       llm_cost(model, sent, got))

    @staticmethod
    def _cleaned(line: str, cleaner: Cleaner) -> str:
        if line.strip() == "data: [DONE]":
            return line
        chunk = json.loads(line[5:])
        for choice in chunk.get("choices") or ():
            delta = choice.setdefault("delta", {})
            text = cleaner.feed(delta.get("content") or "")
            if choice.get("finish_reason"):
                text += cleaner.rest()
            if text or delta.get("content"):
                delta["content"] = text
        return "data: " + json.dumps(chunk, ensure_ascii=False)

    def _here(self, body: dict) -> Iterator[bytes]:
        with self._lock:
            if self._local is None:
                self._local = self._load_local()
            reply = self._local.chat(body["messages"], body.get("tools"))
        delta: dict = {"role": "assistant"}
        if reply["content"]:
            delta["content"] = reply["content"]
        if reply["tool_calls"]:
            delta["tool_calls"] = [
                {"index": i, "id": c.id, "type": "function", "function": {
                    "name": c.function.name, "arguments": c.function.arguments}}
                for i, c in enumerate(reply["tool_calls"])]
        used = reply["usage"]
        for choices, usage in (
                ([{"index": 0, "delta": delta, "finish_reason": None}], None),
                ([{"index": 0, "delta": {}, "finish_reason":
                   reply["finish_reason"]}], None),
                ([], {**used, "total_tokens": sum(used.values())})):
            yield b"data: " + json.dumps({
                "id": "local", "object": "chat.completion.chunk",
                "created": int(time.time()), "model": LOCAL, "choices": choices,
                "usage": usage}, ensure_ascii=False).encode() + b"\n\n"
        yield b"data: [DONE]\n\n"
