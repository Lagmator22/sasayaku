"""Acting for the voice: the model marks how a line is said, the voice does it.

The marks are for the voice only. They are taken out of what goes to the
screen and into the conversation, and put back when that same text is spoken.
"""
from __future__ import annotations

import re

MARKS = re.compile(r"</?(?:happy|sad|angry|fear|confused|whisper|shout)>"
                   r"|\[(?:LAUGH|CRY|SIGH|COUGH)\] ?")
LONGEST = len("</confused>")

HOW_TO_ACT = """

Your voice can act. When the moment is playful, exciting or sad, or the user
asks for expression, mark your words like this: <happy>So good!</happy>, and
likewise <sad>, <confused>, <whisper> or <shout>; and [LAUGH] or [SIGH] where
the sound belongs. At most one mark on a sentence and two sounds in a reply.
Plain requests need no marks. The user never sees them, so never mention them."""


def clean(text: str) -> str:
    return MARKS.sub("", text)


def _key(text: str) -> str:
    return re.sub(r"\s+", "", clean(text))


_TAG_RE = re.compile(r"<(/?)(happy|sad|angry|fear|confused|whisper|shout)>")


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
