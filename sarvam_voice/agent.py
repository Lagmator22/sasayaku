"""One spoken turn: Saaras hears it, OVAT's agent acts, Bulbul answers."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import base64
import os
import queue
import re
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from ovat.agent.events import ANSWER_DELTA, TOOL_ENDED, TOOL_STARTED
from ovat.agent.factory import build_agent, close_agent
from ovat.config.workflow import load_workflow

from sarvam_voice.ledger import ROOT, Ledger, llm_cost
from sarvam_voice.local_speech import ModeState, OfflineTTSRequired
from sarvam_voice.speech import (SarvamSpeech, SpeechError, speakable,
                                 spoken_language)
from sarvam_voice.tasks import TaskStore, now

# Room kept under the cap for one answer: far above what a turn really uses.
TURN_RESERVE_INR = 0.50

# Said before a due reminder. Other languages get the reminder alone.
REMINDER_INTRO = {"hi-IN": "याद दिला रही हूँ: ", "en-IN": "Reminder: "}

CLOCK = "Current time in India: "
CUSTOM_MARK = ("ACTIVE ROLE. The user chose it, so stay in it for every reply. "
               "Where it differs from the general style above, it wins:\n")
EMO_MARK = "Voice delivery mode: "
NEUTRAL = EMO_MARK + "NEUTRAL"
THINK_MARK = "Thinking & retrieval depth: "
MEMORY_MARK = "Persistent user memory (reference automatically; never claim you lack memory):\n"
LANG_MARK = "MANDATORY reply language for THIS turn: "

LANG_LABELS: dict[str, str] = {
    "en-IN": "English (Latin script)",
    "hi-IN": "Hindi (Devanagari script)",
    "pa-IN": "Punjabi (Gurmukhi script)",
    "mr-IN": "Marathi (Devanagari script)",
    "bn-IN": "Bengali (Bengali script)",
    "ta-IN": "Tamil (Tamil script)",
    "te-IN": "Telugu (Telugu script)",
    "gu-IN": "Gujarati (Gujarati script)",
    "kn-IN": "Kannada (Kannada script)",
    "ml-IN": "Malayalam (Malayalam script)",
    "od-IN": "Odia (Odia script)",
}


def with_clock(prompt: str, custom_instructions: str = "",
               memory_block: str | None = None,
               reply_language: str | None = None,
               emotion_level: str | None = None,
               explicit_language: bool = False,
               thinking_mode: str = "balanced") -> str:
    """The instructions, ending with optional custom instructions, expressive
    delivery guidance, thinking depth, persistent user memory from SQLite,
    mandatory reply language, and the live clock."""
    base = (
        prompt
        .split(f"\n\n{CUSTOM_MARK}")[0]
        .split(f"\n\n{EMO_MARK}")[0]
        .split(f"\n\n{THINK_MARK}")[0]
        .split(f"\n\n{MEMORY_MARK}")[0]
        .split(f"\n\n{LANG_MARK}")[0]
        .split(f"\n\n{CLOCK}")[0]
    )
    custom = (custom_instructions or "").strip()
    if custom:
        base += f"\n\n{CUSTOM_MARK}{custom[:4000]}"
    emo = (emotion_level or "").strip().lower()
    if emo == "off":
        base += (
            f"\n\n{NEUTRAL}. Do NOT emit any emotion or sound tags. "
            "Speak in clean, poised, natural prose."
        )
    elif emo == "warm":
        base += (
            f"\n\n{EMO_MARK}WARM. Speak warmly and conversationally; use subtle "
            "tags (<happy>, <whisper>, [LAUGH], [SIGH]) sparingly only when natural, closing "
            "emotion tags (e.g. </happy>) when returning to neutral voice. Never invent other tags."
        )
    elif emo == "expressive":
        base += (
            f"\n\n{EMO_MARK}EXPRESSIVE. Perform lines vividly using ONLY the 12 "
            "supported English tags — emotions (<happy>, <sad>, <angry>, <fear>, <confused>, "
            "<lust>, <whisper>, <shout>, closed with e.g. </happy> when returning to normal voice) and "
            "unclosed sounds ([LAUGH], [SIGH], [CRY], [COUGH]) at pauses. At most 1 emotion and "
            "1-2 sounds per sentence; match wording to the feeling; use native script for Indic "
            "words/places and spoken words for dates/numbers."
        )
    tm = (thinking_mode or "balanced").strip().lower()
    if tm == "fast":
        base += (
            f"\n\n{THINK_MARK}FAST. Give a crisp, direct, concise answer immediately "
            "without unnecessary preamble."
        )
    elif tm == "deep":
        base += (
            f"\n\n{THINK_MARK}DEEP THINKING. Reason thoroughly step-by-step, cross-check "
            "multiple pages/sources from the Knowledge Vault (`search_books` with top_k=10, "
            "`read_book_page` on surrounding pages), cite exact book titles and page numbers, "
            "and synthesize a comprehensive, high-rigor response."
        )
    mem = memory_block
    if mem is None:
        try:
            mem = TaskStore().memory_prompt_block()
        except Exception:
            mem = ""
    if mem and mem.strip():
        base += f"\n\n{MEMORY_MARK}{mem.strip()[:3500]}"
    lang_code = (reply_language or "").strip()
    if lang_code and lang_code != "auto":
        lbl = LANG_LABELS.get(lang_code, lang_code)
        if explicit_language:
            base += (
                f"\n\n{LANG_MARK}CRITICAL OVERRIDE — The user EXPLICITLY selected {lbl} ({lang_code}) "
                f"in the language menu. Even if the user speaks or writes in English or another language, "
                f"you MUST reply 100% in {lbl} ({lang_code}) using its native script. "
                f"This overrides every other language-mirroring instruction."
            )
        else:
            base += (
                f"\n\n{LANG_MARK}Reply STRICTLY in {lbl} ({lang_code}) to match the user's "
                f"spoken language. Do NOT switch to another language unless the user explicitly asks to translate."
            )
    return base + f"\n\n{CLOCK}{now().strftime('%A %Y-%m-%d %H:%M')}"


def _split_speech_chunks(text: str) -> list[str]:
    """Split a multi-sentence reply into an ultra-short first chunk (lowest TTFA)
    followed by larger ~440-char parallel-prefetched chunks for gapless playback."""
    clean_text = text.strip()
    if len(clean_text) <= 95:
        return [clean_text] if clean_text else []
    parts = [p.strip() for p in re.split(r"(?<=[.!?।])\s+", clean_text) if p.strip()]
    if len(parts) <= 1:
        # Split long single sentence on first comma/clause for ultra-fast first audio!
        clause = re.split(r"(?<=[,;—–])\s+", clean_text, maxsplit=1)
        if len(clause) == 2 and 24 <= len(clause[0]) <= 110:
            return [clause[0], clause[1]]
        return [clean_text]
    first = parts[0]
    rest = parts[1:]
    if len(first) > 120:
        clause = re.split(r"(?<=[,;—–])\s+", first, maxsplit=1)
        if len(clause) == 2 and len(clause[0]) >= 24:
            first, rest = clause[0], [clause[1], *rest]
    chunks: list[str] = [first]
    buf = ""
    for p in rest:
        if buf and len(buf) + len(p) + 1 > 440:
            chunks.append(buf)
            buf = p
        else:
            buf = f"{buf} {p}".strip() if buf else p
    if buf:
        chunks.append(buf)
    return chunks


# A sentence that is finished: its end mark, then a space or a new line.
SENTENCE_END = re.compile(r"[.!?।…]+[\"'”’)\]]*\s")
NOT_AN_END = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|St|vs|etc|No|Rs|e\.g|i\.e)|\b[A-Z]|(?:^|\s)\d+)\.\s$")


def first_sentences(text: str, least: int) -> str:
    """The finished sentences at the start of `text`, once there are `least`
    characters of them. "" when there is nothing to say yet."""
    for end in SENTENCE_END.finditer(text):
        if end.end() >= least and not NOT_AN_END.search(text[:end.end()]):
            return text[:end.end()]
    return ""


class SpokenReply:
    """Says a reply while it is still being written.

    The first finished sentence goes to Bulbul at once and the rest follows in
    larger parts, made in parallel and handed out in order."""

    def __init__(self, speech, language: str, aloud: bool = True):
        self._speech, self._language, self._aloud = speech, language, aloud
        self._pool: ThreadPoolExecutor | None = None
        self._parts: list = []              # (text, future), in speaking order
        self._written = ""                  # this model reply so far
        self._taken = 0                     # how much of it is being said
        self._count = 0
        self._local = False
        self._started = time.monotonic()
        self.rest = ""                      # what could not be said online

    @property
    def waiting(self) -> bool:
        return bool(self._parts)

    def write(self, piece: str) -> None:
        if not self._aloud:
            return
        self._written += piece
        open_part = self._written[self._taken:]
        if part := first_sentences(open_part, 12 if not self._taken else 220):
            self._taken += len(part)
            self._send(part)

    def next_reply(self) -> None:
        """A tool runs now, and the model starts a new reply after it."""
        left = self._written[self._taken:].strip()
        if left and self._taken:
            self._send(left)
        self._written, self._taken = "", 0

    def go_local(self) -> None:
        self._aloud = False
        self._local = True

    def finish(self, answer: str) -> None:
        """The final answer is known: say what of it was not said yet."""
        if self._local:
            self.rest = ""
            raise OfflineTTSRequired(answer, spoken_language(answer, self._language))
        said = self._written[:self._taken].strip()
        answer = answer.strip()
        left = answer[len(said):] if said and answer.startswith(said) else answer
        for part in _split_speech_chunks(left):
            if speakable(part):
                self._send(part)

    def _send(self, text: str) -> None:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=3)
        self._parts.append((text, self._pool.submit(self.say, text)))

    def say(self, text: str) -> dict | None:
        for _ in range(2):
            try:
                return self._speech.speak(text, self._language)
            except OfflineTTSRequired:
                raise
            except SpeechError:
                continue
        return None

    def ready_now(self, wait: float = 0) -> Iterator[dict]:
        """The parts that can be played, never out of order."""
        while self._parts:
            text, future = self._parts[0]
            try:
                spoken = future.result(timeout=wait)
            except TimeoutError:
                return
            except OfflineTTSRequired:
                self.rest = " ".join(t for t, _ in self._parts)
                self._parts.clear()
                raise
            self._parts.pop(0)
            if spoken:
                yield {"type": "audio", "wav": base64.b64encode(spoken["audio"]).decode(),
                       "language": spoken["language"], "chunk": self._count,
                       "seconds": round(time.monotonic() - self._started, 2)}
                self._count += 1

    def close(self) -> None:
        self._parts.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None


# Things that change by the day. Answered from memory they come out made up:
# a spoken "today's headlines" once got three invented ones (2026-12-29).
LIVE = re.compile(
    r"\b(news|headlines?|weather|temperature|forecast|scores?|who won|latest|"
    r"(?:gold|silver|petrol|diesel|share|stock|bitcoin) (?:price|rate)s?|price of|"
    r"exchange rate|search (?:the )?(?:web|internet|online)|google)\b"
    r"|समाचार|ख़?बर|हेडलाइन|मौसम|तापमान|स्कोर|भाव|செய்தி|வானிலை|వార్తలు|వాతావరణ|"
    r"খবর|আবহাওয়া|बातम्या|हवामान|સમાચાર|હવામાન|ಸುದ್ದಿ|ಹವಾಮಾನ|വാർത്ത|കാലാവസ്ഥ|ਖ਼?ਬਰ|ਮੌਸਮ|ଖବର|ପାଣିପାଗ", re.I)
LOOK_IT_UP = ("[This needs live information. Call web_search first and answer only from "
              "what it finds. If it finds nothing, say so.]")


class TurnCancelled(RuntimeError):
    """The person interrupted, or closed the page."""


class VoiceAgent:
    def __init__(self, speech: SarvamSpeech, ledger: Ledger,
                 workflow: Path = ROOT / "workflow.yml",
                 store: TaskStore | None = None,
                 mode: ModeState | None = None,
                 get_local_llm=None,
                 extra_env: dict[str, str] | None = None,
                 vault=None):
        self.speech = speech
        self.vault = vault          # () -> what documents there are, in words
        self.ledger = ledger
        self.mode = mode
        self._get_local_llm = get_local_llm
        self.config = load_workflow(str(workflow))
        if (self.mode is not None and self.mode.offline
                and self.config.model.ovms_api_key_env
                and not os.environ.get(self.config.model.ovms_api_key_env)):
            self.config.model.ovms_api_key_env = None
        self.store = store or TaskStore()
        for tool in self.config.tools:
            if tool.type == "mcp_stdio" and tool.command[0] == "python":
                tool.command[0] = sys.executable
                tool.env = {**(tool.env or {}),
                            "VOICE_TASKS_DB": self.store.path,
                            **(extra_env or {})}
        self.agent = build_agent(self.config)
        self._cloud_llm = self.agent.llm
        self._used: list[str] = []
        self._was: tuple[str, str] | None = None    # role and language so far
        self._step_q: queue.Queue | None = None
        self._stopped = threading.Event()
        self.agent.events.subscribe(self._note_tool)

    def _note_tool(self, event) -> None:
        if event.type == ANSWER_DELTA and self._step_q is not None:
            self._step_q.put({"type": "_said", "text": event.data.get("text") or ""})
        elif event.type == TOOL_STARTED and self._step_q is not None:
            args = event.data.get("arguments") or {}
            self._step_q.put({
                "type": "tool_start",
                "name": event.data.get("name", "tool"),
                "args": args,
            })
        elif event.type == TOOL_ENDED:
            if event.data.get("status") == "ok":
                self._used.append(event.data["name"])
            if self._step_q is not None:
                self._step_q.put({
                    "type": "tool_end",
                    "name": event.data.get("name", "tool"),
                    "status": event.data.get("status", "ok"),
                    "duration_s": round(float(event.data.get("duration_s") or 0.0), 2),
                })

    def close(self) -> None:
        close_agent(self.agent)

    def reset(self) -> None:
        keep = 1 if self.config.agent.system_prompt else 0
        self.agent.session.replace(self.agent.session.snapshot()[:keep])

    def seed(self, messages: list[dict], only_if_empty: bool = False) -> bool:
        """Continue a saved chat: the page keeps the chats, the agent only the
        one it is in. False if it was left as it is."""
        if only_if_empty and any(m.get("role") == "user"
                                 for m in self.agent.session.snapshot()):
            return False
        turns: list[dict] = []
        for m in messages[-16:]:
            role, text = m.get("role"), str(m.get("text") or m.get("content") or "").strip()
            if role not in ("user", "assistant") or not text:
                continue
            if turns and turns[-1]["role"] == role:
                turns[-1]["content"] += "\n" + text[:2000]
            else:
                turns.append({"role": role, "content": text[:2000]})
        while turns and turns[0]["role"] != "user":
            turns.pop(0)
        if turns and turns[-1]["role"] == "user":
            turns.pop()             # nobody answered it
        self.reset()
        self._was = ("", "")            # say both again: these replies are old
        self.agent.session.replace([*self.agent.session.snapshot(), *turns])
        return True

    def cancel(self) -> None:
        """End the turn in progress at once. Safe from any thread."""
        self._stopped.set()
        self.agent.events.stop.set()

    def ready(self) -> None:
        """The next turn may run (after `cancel`)."""
        self._stopped.clear()
        self.agent.events.stop.clear()

    def _use_offline_llm(self) -> bool:
        return bool(self.mode is not None and self.mode.offline
                    and self._get_local_llm is not None)

    def _run_llm(self, text: str, offline: bool) -> str:
        self.agent.llm = self._get_local_llm() if offline else self._cloud_llm
        return self.agent.run(text)

    def _answer(self, text: str, custom_instructions: str = "",
                reply_language: str | None = None,
                explicit_language: bool = False,
                thinking_mode: str = "balanced") -> str:
        offline = self._use_offline_llm()
        if not offline:
            self.ledger.check(TURN_RESERVE_INR)
        before = len(self.agent.session.snapshot())
        self._used.clear()
        sp_online = getattr(self.speech, "online", self.speech)
        emo = getattr(sp_online, "emotion_level", None) if sp_online is not None else None
        first = self.agent.session.messages[0]
        first["content"] = with_clock(
            first["content"],
            custom_instructions,
            memory_block="\n\n".join(filter(None, (
                self.store.memory_prompt_block(), self.vault() if self.vault else ""))),
            reply_language=reply_language,
            emotion_level=emo,
            explicit_language=explicit_language,
            thinking_mode=thinking_mode,
        )
        llm_input = text
        if explicit_language and reply_language and reply_language != "auto":
            lbl = LANG_LABELS.get(reply_language, reply_language)
            llm_input = f"[Mandatory output language: {lbl} ({reply_language})]\n{text}"
        # The model copies the style of its earlier replies. When the person has
        # just changed the role or the language, the prompt alone loses to them.
        role, chat = custom_instructions.strip(), before > 1
        live = bool(LIVE.search(text)) and not offline
        spoken_so_far = self._was[1] if self._was is not None else ""
        if (reply_language in LANG_LABELS and not explicit_language
                and (role or chat) and (live or reply_language != spoken_so_far)):
            llm_input = f"[Reply in {LANG_LABELS[reply_language]}]\n{llm_input}"
        if chat and self._was is not None:
            if role != self._was[0]:
                now_be = ("From now on follow ACTIVE ROLE." if role
                          else "Drop it and speak in your own usual way again.")
                llm_input = f"[Your role has changed. {now_be}]\n{llm_input}"
        if live:
            llm_input = f"{LOOK_IT_UP}\n{llm_input}"
        used_offline = offline
        try:
            answer = self._run_llm(llm_input, offline)
        except Exception as exc:
            self.agent.session.truncate(before)   # no half-finished turn
            if (not offline and self.mode is not None
                    and self._get_local_llm is not None
                    and self._looks_offline_error(exc)):
                self.mode.mark_offline(f"Could not reach Sarvam ({type(exc).__name__}).")
                used_offline = True
                self._used.clear()
                answer = self._run_llm(text, True)
            else:
                raise
        finally:
            if not used_offline:
                model = self.config.model.name
                for turn in self.agent.last_trace.get("turns", ()):
                    sent = turn.get("prompt_tokens") or 0
                    got = turn.get("completion_tokens") or 0
                    self.ledger.record(f"LLM ({model})", f"{sent} in / {got} out",
                                       llm_cost(model, sent, got))
        self._was = (role, reply_language or "")
        if self._stopped.is_set():
            self.agent.session.truncate(before)
            raise TurnCancelled("Stopped.")
        if self.agent.last_trace["totals"].get("failed"):
            self.agent.session.truncate(before)
            raise SpeechError(answer.removeprefix("Error: "))
        return answer.strip()

    @staticmethod
    def _looks_offline_error(exc: Exception) -> bool:
        name = type(exc).__name__
        text = str(exc).lower()
        return ("Connection" in name or "Timeout" in name
                or "connect" in text or "name or service not known" in text
                or "getaddrinfo" in text or "network" in text)

    def turn(self, audio: bytes | None = None, *, text: str | None = None,
             custom_instructions: str = "",
             stream_steps: bool = False,
             speak_reply: bool = True,
             language_hint: str | None = None,
             thinking_mode: str = "balanced",
             image_bytes: bytes | None = None,
             image_mime: str = "image/png",
             images: list[tuple[bytes, str, str]] | None = None,
             vision=None) -> Iterator[dict]:
        """Events for the page, each sent as soon as it is ready."""
        started = time.monotonic()
        mode_name = "offline" if (self.mode and self.mode.offline) else "online"
        if text is not None:
            clean_txt = text.strip()
            heard = {
                "text": clean_txt,
                "language": language_hint or spoken_language(clean_txt, None),
                "cached": False,
                "engine": "text",
            }
            yield {"type": "heard", "text": clean_txt,
                   "language": heard["language"], "seconds": 0.0,
                   "cached": False, "engine": "text", "mode": mode_name}
        else:
            heard = self.speech.transcribe(audio or b"")
            stt_s = time.monotonic() - started
            mode_name = "offline" if (self.mode and self.mode.offline) else "online"
            yield {"type": "heard", "text": heard["text"],
                   "language": heard["language"], "seconds": round(stt_s, 2),
                   "cached": heard["cached"],
                   "engine": heard.get("engine", "saaras"), "mode": mode_name}
        if not heard["text"]:
            if stream_steps:
                yield {"type": "silence"}
            else:
                yield {"type": "error", "message": "I did not hear any words."}
            return

        # Determine exact target reply language: honor explicit language selector
        # (X-Language / Settings override) FIRST; only mirror spoken language in Auto mode!
        sp_online = getattr(self.speech, "online", self.speech)
        pref_lang = getattr(sp_online, "language_override", "auto") or "auto"
        hint_lang = (language_hint or "").strip()
        if hint_lang and hint_lang != "auto":
            target_lang = hint_lang
            explicit_lang = True
        elif pref_lang and pref_lang != "auto":
            target_lang = pref_lang
            explicit_lang = True
        else:
            target_lang = heard.get("language") or "en-IN"
            explicit_lang = False

        mark = time.monotonic()
        voice = SpokenReply(self.speech, target_lang,
                            aloud=speak_reply and stream_steps)
        batch = list(images or [])
        if not batch and image_bytes:
            batch = [(image_bytes, image_mime, "")]
        if batch and vision is not None:
            if stream_steps:
                yield {"type": "tool_start", "name": "gemma4_vision",
                       "args": {"images": len(batch), "question": heard["text"][:120]}}
            question = heard["text"]
            lang_lbl = LANG_LABELS.get(target_lang, target_lang)
            question = f"{question}\n(Reply strictly in {lang_lbl}.)"
            if custom_instructions.strip():
                question = f"{question}\n(Role System Prompt:\n{custom_instructions.strip()[:1800]})"
            if len(batch) > 1 and hasattr(vision, "explain_many"):
                answer = vision.explain_many(batch, question=question)
            else:
                b, m, c = batch[0]
                answer = vision.explain(b, question=question, mime=m, citation=c)
            self._used = ["gemma4_vision"]
            if stream_steps:
                yield {"type": "tool_end", "name": "gemma4_vision", "status": "ok",
                       "duration_s": round(time.monotonic() - mark, 2)}
        elif stream_steps:
            step_q: queue.Queue = queue.Queue()
            box: dict = {}

            def _run() -> None:
                try:
                    box["answer"] = self._answer(
                        heard["text"], custom_instructions,
                        reply_language=target_lang,
                        explicit_language=explicit_lang,
                        thinking_mode=thinking_mode,
                    )
                except BaseException as exc:
                    box["error"] = exc
                finally:
                    step_q.put(None)

            self._step_q = step_q
            worker = threading.Thread(target=_run, daemon=True)
            worker.start()
            finished = False
            try:
                while True:
                    try:
                        ev = step_q.get(timeout=0.05 if voice.waiting else None)
                    except queue.Empty:
                        ev = {"type": "_tick"}
                    if ev is None:
                        break
                    if ev["type"] == "_said":
                        voice.write(ev["text"])
                    elif ev["type"] != "_tick":
                        if ev["type"] == "tool_start":
                            voice.next_reply()
                        yield ev
                    try:
                        yield from voice.ready_now()
                    except OfflineTTSRequired:
                        voice.go_local()    # said by the page, once it is whole
                finished = True
            finally:
                if not finished:            # the page went away
                    self.cancel()
                    voice.close()
                worker.join(timeout=30)
                self._step_q = None
            if "error" in box:
                voice.close()
                raise box["error"]
            answer = box["answer"]
        else:
            answer = self._answer(
                heard["text"], custom_instructions,
                reply_language=target_lang,
                explicit_language=explicit_lang,
                thinking_mode=thinking_mode,
            )

        mode_name = "offline" if (self.mode and self.mode.offline) else "online"
        yield {"type": "answer", "text": answer, "tools": list(self._used),
               "seconds": round(time.monotonic() - mark, 2),
               "mode": mode_name}

        if speak_reply:
            mark = time.monotonic()
            try:
                if stream_steps:
                    voice.finish(answer)
                    while voice.waiting:
                        if self._stopped.is_set():
                            raise TurnCancelled("Stopped.")
                        yield from voice.ready_now(wait=0.1)
                else:
                    spoken = voice.say(answer)
                    if spoken:
                        yield {"type": "audio", "wav": base64.b64encode(spoken["audio"]).decode(),
                               "language": spoken["language"], "chunk": 0,
                               "seconds": round(time.monotonic() - mark, 2)}
            except OfflineTTSRequired as local_tts:
                yield {"type": "audio_local", "text": voice.rest or answer,
                       "language": local_tts.language,
                       "seconds": round(time.monotonic() - mark, 2)}
            finally:
                voice.close()
        mode_name = "offline" if (self.mode and self.mode.offline) else "online"
        yield {"type": "done", "seconds": round(time.monotonic() - started, 2),
               "spent": round(self.ledger.spent(), 2), "cap": self.ledger.cap,
               "mode": mode_name}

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
        except OfflineTTSRequired as local_tts:
            spoken["offline"] = True
            spoken["language"] = local_tts.language
        except (SpeechError, RuntimeError) as exc:
            spoken["problem"] = str(exc)    # still shown on the page
        return spoken
