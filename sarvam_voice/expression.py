"""Acting for the voice: the model marks how a line is said, the voice does it.

The marks are for the voice only. They are taken out of what goes to the
screen and into the conversation, and put back when that same text is spoken.
"""
from __future__ import annotations

import re

MARKS = re.compile(r"</?(?:happy|sad|angry|fear|confused|lust|whisper|shout)>"
                   r"|\[(?:LAUGH|CRY|SIGH|COUGH)\] ?")
_BAD_SOUND_CLOSE = re.compile(r"\[/(?:LAUGH|CRY|SIGH|COUGH)\]", re.I)
_BAD_STAGE_DIR = re.compile(
    r"\((?:whispering|laughing|sighing|crying|shouting|smiling|chuckling|giggles|pauses?)\)",
    re.I,
)
LONGEST = len("</confused>")

HOW_TO_ACT = """

Your voice can act and perform with natural emotion and realistic speech delivery:
- Tags (always in English, never mention or explain them):
  Emotion tags (place before the sentence, close with </tag> when returning to normal voice):
  <happy>, <sad>, <angry>, <fear>, <confused>, <lust>, <whisper>, <shout>.
  Sound tags (place at natural pauses, NEVER close them): [LAUGH], [SIGH], [CRY], [COUGH].
- Use at most ONE emotion tag and ONE or TWO sound tags per sentence. Match the
  emotion naturally to the story, tone, or user's mood; close tags cleanly when
  returning to neutral narration.
- Full reading rule: When the user asks you to read a full paragraph, page,
  chapter, story, or whole book aloud, NEVER refuse, summarize, or cut it short
  — read it completely and performatively with appropriate emotion tags and
  natural pauses until finished (the user can interrupt you hands-free anytime).
- Write the way people actually speak: short expressive sentences, words that
  match the feeling, commas for short pauses, '...' for hesitation, '!' for
  energy, and line breaks for longer pauses.
- Script & pronunciation rules for crystal-clear speech:
  1. Write every Indian language in its OWN native script (e.g. आपका order confirm हो गया है — never Romanise Hindi, Punjabi, Marathi, Bengali, Tamil, Telugu, Kannada, Malayalam, Gujarati, or Odia).
  2. Write Indian names and places in native script even in English text (e.g. वाराणसी instead of Varanasi).
  3. Write dates and numbers as spoken words (e.g. "3 November", not "3/11").
  4. Never output Markdown, SSML, HTML, stage directions like (whispering), or unsupported tags like [YAWN] or [/LAUGH]."""


def sanitize_for_tts(text: str) -> str:
    """Remove malformed/unsupported stage directions or closed sound tags so TTS
    never speaks them out loud, while preserving the 12 valid expression tags."""
    text = _BAD_SOUND_CLOSE.sub("", text)
    text = _BAD_STAGE_DIR.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def split_marked_pieces(text: str, limit: int = 500) -> list[str]:
    """Split expressive marked text at sentence boundaries under `limit` chars,
    repeating any open emotion tag at the start of each continuation chunk so
    emotion never fades and tags stay balanced. Never returns a tag-only chunk."""
    text = sanitize_for_tts(text)
    if not text:
        return []
    if len(text) <= limit:
        return [text] if clean(text).strip() else []

    pieces: list[str] = []
    rest = text
    active_tags: list[str] = []
    while rest:
        prefix = "".join(f"<{t}>" for t in active_tags)
        budget = max(80, limit - len(prefix) - 24)
        if len(rest) <= budget:
            chunk = rest
            rest = ""
        else:
            cut = rest[:budget]
            # Avoid cutting inside a tag like <happy> or [LAUGH]
            open_lt = cut.rfind("<")
            close_gt = cut.rfind(">")
            if open_lt > close_gt:
                cut = cut[:open_lt]
            open_lb = cut.rfind("[")
            close_rb = cut.rfind("]")
            if open_lb > close_rb:
                cut = cut[:open_lb]
            end = max(cut.rfind(m) for m in ("।", ".", "?", "!"))
            if end > int(len(cut) * 0.35):
                chunk = cut[:end + 1]
            else:
                sp = cut.rfind(" ")
                chunk = cut[:sp] if sp > 20 else cut
            rest = rest[len(chunk):].lstrip()

        full_chunk = (prefix + chunk).strip()
        # Track emotion tags still open at the end of this chunk
        open_now = list(active_tags)
        for m in _TAG_RE.finditer(chunk):
            closing, tag = bool(m.group(1)), m.group(2)
            if not closing:
                if tag not in open_now:
                    open_now.append(tag)
            elif tag in open_now:
                open_now.remove(tag)
        # Close tags cleanly at end of chunk so each TTS request is self-contained
        if open_now and rest:
            full_chunk = full_chunk + "".join(f"</{t}>" for t in reversed(open_now))
        active_tags = open_now
        if clean(full_chunk).strip():
            pieces.append(full_chunk)
    return pieces


def clean(text: str) -> str:
    return MARKS.sub("", text)


def _key(text: str) -> str:
    return re.sub(r"\s+", "", clean(text))


_TAG_RE = re.compile(r"<(/?)(happy|sad|angry|fear|confused|lust|whisper|shout)>")


def _extract_marked_slice(marked: str, target_key: str) -> str | None:
    """Return the marked substring corresponding to a clean chunk (preserving
    inline [LAUGH]/[SIGH] marks and balancing any enclosing <emotion> tags)."""
    if not target_key:
        return None
    # Mark indices belonging to expression tags so we only match spoken text
    skip = [False] * len(marked)
    for m in MARKS.finditer(marked):
        for i in range(m.start(), m.end()):
            skip[i] = True
    clean_chars: list[str] = []
    orig_idx: list[int] = []
    for i, ch in enumerate(marked):
        if not skip[i] and not ch.isspace():
            clean_chars.append(ch)
            orig_idx.append(i)
    pos = "".join(clean_chars).find(target_key)
    if pos < 0:
        return None
    start = orig_idx[pos]
    end = orig_idx[pos + len(target_key) - 1] + 1

    # Expand left to include immediately attached opening tags or sound cues
    while start > 0:
        prefix = marked[:start].rstrip()
        m_end = None
        for m in MARKS.finditer(prefix):
            if m.end() == len(prefix):
                m_end = m
        if m_end and not m_end.group(0).startswith("</"):
            start = m_end.start()
        else:
            break

    # Expand right to include immediately attached closing tags or trailing sounds
    while end < len(marked):
        rest = marked[end:]
        ws = len(rest) - len(rest.lstrip())
        m = MARKS.match(rest, ws)
        if m and (m.group(0).startswith("</") or m.group(0).startswith("[")):
            end += m.end()
        else:
            break

    snippet = marked[start:end].strip()

    # Balance any enclosing <emotion> tag that opened before `start`
    open_before: list[str] = []
    for m in _TAG_RE.finditer(marked[:start]):
        closing, tag = bool(m.group(1)), m.group(2)
        if not closing:
            open_before.append(tag)
        elif tag in open_before:
            open_before.remove(tag)
    if open_before:
        snippet = "".join(f"<{t}>" for t in open_before) + snippet

    # Balance any <emotion> tag still open at the end of `snippet`
    open_now: list[str] = []
    for m in _TAG_RE.finditer(snippet):
        closing, tag = bool(m.group(1)), m.group(2)
        if not closing:
            open_now.append(tag)
        elif tag in open_now:
            open_now.remove(tag)
    if open_now:
        snippet = snippet + "".join(f"</{t}>" for t in reversed(open_now))
    return snippet


class Script:
    """Remembers how recent replies are to be said."""

    def __init__(self, most: int = 20):
        self._most = most
        self._marked: dict[str, str] = {}

    def remember(self, marked: str) -> None:
        if MARKS.search(marked):
            self._marked[_key(marked)] = marked
            while len(self._marked) > self._most:
                del self._marked[next(iter(self._marked))]

    def acted(self, text: str) -> str:
        key = _key(text)
        if key in self._marked:
            return self._marked[key]
        # Support sentence-chunked streaming: locate this chunk inside recent replies
        for marked in reversed(tuple(self._marked.values())):
            sliced = _extract_marked_slice(marked, key)
            if sliced is not None:
                return sliced
        return text


class Cleaner:
    """Takes the marks out of a reply that arrives in small pieces."""

    def __init__(self):
        self.marked = ""
        self._held = ""
        self._space = False         # what was shown last ended with a space

    def feed(self, piece: str) -> str:
        """The part of the reply that can be shown now."""
        self.marked += piece
        text = self._ready(clean(self._held + piece))
        if self._space:             # a mark stood between two spaces
            text = text.lstrip(" ")
        if text:
            self._space = text.endswith(" ")
        return text

    def _ready(self, text: str) -> str:
        # The start of a mark may be here and its end in the next piece.
        at = max(text.rfind("<"), text.rfind("["))
        if at >= 0 and len(text) - at < LONGEST:
            self._held = text[at:]
            return text[:at]
        self._held = ""
        return text

    def rest(self) -> str:
        held, self._held = self._held, ""
        return held
