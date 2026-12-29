"""One spoken turn: Saaras hears it, OVAT's agent acts, Bulbul answers."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import base64
import os
import queue
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from ovat.agent.events import TOOL_ENDED, TOOL_STARTED
from ovat.agent.factory import build_agent, close_agent
from ovat.config.workflow import load_workflow

from sarvam_voice.ledger import ROOT, Ledger, llm_cost
from sarvam_voice.local_speech import ModeState, OfflineTTSRequired
from sarvam_voice.speech import SarvamSpeech, SpeechError, spoken_language
from sarvam_voice.tasks import TaskStore, now

# Room kept under the cap for one answer: far above what a turn really uses.
TURN_RESERVE_INR = 0.50

# Said before a due reminder. Other languages get the reminder alone.
REMINDER_INTRO = {"hi-IN": "याद दिला रही हूँ: ", "en-IN": "Reminder: "}

CLOCK = "Current time in India: "
CUSTOM_MARK = "User custom instructions: "
EMO_MARK = "Voice delivery mode: "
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
            f"\n\n{EMO_MARK}NEUTRAL. Do NOT emit any emotion or sound tags. "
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
            "<lust>, <whisper>, <shout>, closed with </tag> when returning to normal voice) and "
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
    import re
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


class VoiceAgent:
    def __init__(self, speech: SarvamSpeech, ledger: Ledger,
                 workflow: Path = ROOT / "workflow.yml",
                 store: TaskStore | None = None,
                 mode: ModeState | None = None,
                 get_local_llm=None,
                 extra_env: dict[str, str] | None = None):
        self.speech = speech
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
        self._step_q: queue.Queue | None = None
        self.agent.events.subscribe(self._note_tool)

    def _note_tool(self, event) -> None:
        if event.type == TOOL_STARTED and self._step_q is not None:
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
            memory_block=self.store.memory_prompt_block(),
            reply_language=reply_language,
            emotion_level=emo,
            explicit_language=explicit_language,
            thinking_mode=thinking_mode,
        )
        llm_input = text
        if explicit_language and reply_language and reply_language != "auto":
            lbl = LANG_LABELS.get(reply_language, reply_language)
            llm_input = f"[Mandatory output language: {lbl} ({reply_language})]\n{text}"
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
            try:
                while True:
                    ev = step_q.get()
                    if ev is None:
                        break
                    yield ev
                worker.join()
            finally:
                self._step_q = None
            if "error" in box:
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
            chunks = [c for c in (_split_speech_chunks(answer) if stream_steps else [answer]) if c.strip()]
            def _synth(piece: str) -> dict | None:
                try:
                    return self.speech.speak(piece, target_lang)
                except OfflineTTSRequired:
                    raise
                except SpeechError:
                    try:
                        return self.speech.speak(piece, target_lang)
                    except OfflineTTSRequired:
                        raise
                    except SpeechError:
                        return None
            try:
                if len(chunks) <= 1:
                    for idx, piece in enumerate(chunks):
                        spoken = _synth(piece)
                        if not spoken:
                            continue
                        yield {"type": "audio", "wav": base64.b64encode(spoken["audio"]).decode(),
                               "language": spoken["language"],
                               "chunk": idx,
                               "seconds": round(time.monotonic() - mark, 2)}
                else:
                    # Prefetch chunks 2+ in parallel while chunk 1 starts playing immediately
                    # so multi-sentence / multi-paragraph replies play seamlessly with ~0 gap!
                    with ThreadPoolExecutor(max_workers=min(3, len(chunks))) as pool:
                        futs = [pool.submit(_synth, p) for p in chunks]
                        for idx, fut in enumerate(futs):
                            spoken = fut.result()
                            if not spoken:
                                continue
                            yield {"type": "audio", "wav": base64.b64encode(spoken["audio"]).decode(),
                                   "language": spoken["language"],
                                   "chunk": idx,
                                   "seconds": round(time.monotonic() - mark, 2)}
            except OfflineTTSRequired as local_tts:
                yield {"type": "audio_local", "text": answer,
                       "language": local_tts.language,
                       "seconds": round(time.monotonic() - mark, 2)}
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
