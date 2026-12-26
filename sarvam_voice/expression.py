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
        return self._marked.get(_key(text), text)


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
