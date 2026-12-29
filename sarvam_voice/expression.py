"""Acting for the voice: the model marks how a line is said, the voice does it.

The marks are for the voice only. They are taken out of what goes to the
screen and into the conversation, and put back when that same text is spoken.
"""
from __future__ import annotations

import re

MARKS = re.compile(r"</?(?:tag|happy|sad|angry|fear|confused|lust|whisper|shout)>"
                   r"|\[(?:LAUGH|CRY|SIGH|COUGH)\] ?")
# What the model sometimes writes instead: never shown and never spoken.
_NOT_MARKS = re.compile(r"</?(?:tag|neutral|calm|excited|warm|surprised|curious|serious|friendly|cheerful|normal|"
                        r"gentle|soft|smile|smiling|proud|concerned|confident|playful|thoughtful|pause|laugh|sigh)>|\[/?(?:happy|sad|angry|fear|confused|lust|whisper|shout|tag)\] ?")
_BAD_SOUND_CLOSE = re.compile(r"\[/(?:LAUGH|CRY|SIGH|COUGH)\]", re.I)
_BAD_STAGE_DIR = re.compile(
    r"\((?:whispering|laughing|sighing|crying|shouting|smiling|chuckling|giggles|pauses?)\)",
    re.I,
)
LONGEST = len("</thoughtful>")

HOW_TO_ACT = """

Your voice can act and perform with natural emotion and realistic speech delivery:
- Tags (always in English, never mention or explain them):
  Emotion tags (place before the sentence, close with e.g. </happy> when returning to normal voice):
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
  2. In English text write only names of people and places in India in native script (e.g. वाराणसी instead of Varanasi). Every other name stays in English letters (Mount Everest, Paris).
  3. Write dates, years, and numbers as spoken words (e.g. "twenty twenty-six", "3 November", not "3/11").
  4. Never output Markdown (**bold**, *italic*, headings, backticks), SSML, HTML, stage directions like (whispering), or unsupported tags like [YAWN] or [/LAUGH]."""

_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.M)
_MD_MARKERS_RE = re.compile(r"\*\*|__|[*`#]")

_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_ORD_SPECIAL = {
    1: "first", 2: "second", 3: "third", 5: "fifth", 8: "eighth",
    9: "ninth", 12: "twelfth", 20: "twentieth", 30: "thirtieth",
}
_MONTHS = (
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def _int_to_words(n: int) -> str:
    """Convert a non-negative integer (0..999_999_999) into natural spoken English words."""
    if n < 0:
        return "minus " + _int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] if r == 0 else f"{_TENS[t]}-{_ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} hundred" if r == 0 else f"{_ONES[h]} hundred {_int_to_words(r)}"
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        return f"{_int_to_words(th)} thousand" if r == 0 else f"{_int_to_words(th)} thousand {_int_to_words(r)}"
    if n < 1_000_000_000:
        m, r = divmod(n, 1_000_000)
        return f"{_int_to_words(m)} million" if r == 0 else f"{_int_to_words(m)} million {_int_to_words(r)}"
    return str(n)


def _ordinal_to_words(n: int) -> str:
    if n in _ORD_SPECIAL:
        return _ORD_SPECIAL[n]
    if 20 < n < 100 and n % 10 != 0:
        t, r = divmod(n, 10)
        return f"{_TENS[t]}-{_ordinal_to_words(r)}"
    w = _int_to_words(n)
    if w.endswith("y"):
        return w[:-1] + "ieth"
    if w.endswith("e"):
        return w[:-1] + "th"
    return w + "th"


def _year_to_words(year: int) -> str:
    """Speak 4-digit years naturally: 2026 -> 'twenty twenty-six', 2005 -> 'two thousand five'."""
    if year == 2000:
        return "two thousand"
    if 2001 <= year <= 2009:
        return f"two thousand {_ONES[year - 2000]}"
    hi, lo = divmod(year, 100)
    if lo == 0:
        return f"{_int_to_words(hi)} hundred"
    if lo < 10:
        return f"{_int_to_words(hi)} oh {_ONES[lo]}"
    return f"{_int_to_words(hi)} {_int_to_words(lo)}"


def _num_str_to_words(raw: str) -> str:
    clean_num = raw.replace(",", "")
    if "." in clean_num:
        left, right = clean_num.split(".", 1)
        left_w = _int_to_words(int(left)) if left.isdigit() else left
        right_w = " ".join(_ONES[int(d)] for d in right if d.isdigit())
        return f"{left_w} point {right_w}".strip()
    if clean_num.isdigit():
        val = int(clean_num)
        if 1900 <= val <= 2099 and len(clean_num) == 4:
            return _year_to_words(val)
        return _int_to_words(val)
    return raw


def _normalize_plain_segment(seg: str) -> str:
    """Normalize Markdown, dates, times, currencies, years & numbers in a
    tag-free text segment so expressive TTS (where server preprocessing is
    disabled) pronounces every date, year, and number naturally."""
    if not seg:
        return seg
    # Strip Markdown formatting so TTS never speaks asterisks or hashes
    seg = _MD_LINK_RE.sub(r"\1", seg)
    seg = _MD_HEADING_RE.sub("", seg)
    seg = _MD_MARKERS_RE.sub("", seg)

    # ISO dates: 2026-12-28 -> twenty-eighth December twenty twenty-six
    def _iso_date(m: re.Match) -> str:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{_ordinal_to_words(d)} {_MONTHS[mo]} {_year_to_words(y)}"
        return m.group(0)
    seg = re.sub(r"\b(19\d\d|20\d\d)-(0?[1-9]|1[0-2])-(0?[1-9]|[12]\d|3[01])\b", _iso_date, seg)

    # Slash/dash dates: 28/12/2026 or 3/11 -> spoken day + month (+ year)
    def _slash_date(m: re.Match) -> str:
        d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
        if not (1 <= mo <= 12 and 1 <= d <= 31):
            return m.group(0)
        base = f"{_ordinal_to_words(d)} {_MONTHS[mo]}"
        if y:
            yv = int(y)
            if yv < 100:
                yv += 2000
            return f"{base} {_year_to_words(yv)}"
        return base
    seg = re.sub(r"\b(0?[1-9]|[12]\d|3[01])/(0?[1-9]|1[0-2])(?:/(19\d\d|20\d\d|\d{2}))?\b", _slash_date, seg)

    # Times: 2:15 PM, 5:05 AM, 14:30 -> two fifteen PM, five oh five AM
    def _time_sub(m: re.Match) -> str:
        h, mi, ap = int(m.group(1)), int(m.group(2)), (m.group(3) or "").strip()
        if h > 23 or mi > 59:
            return m.group(0)
        hw = _int_to_words(h)
        if mi == 0:
            return f"{hw} {ap}".strip() if ap else f"{hw} o'clock"
        if mi < 10:
            mw = f"oh {_ONES[mi]}"
        else:
            mw = _int_to_words(mi)
        return f"{hw} {mw} {ap}".strip()
    seg = re.sub(r"\b(\d{1,2}):([0-5]\d)\s*(AM|PM|am|pm|a\.m\.|p\.m\.)?\b", _time_sub, seg)

    # Currencies: ₹750, Rs. 750, INR 750, $100 -> spoken words + unit
    def _rupee(m: re.Match) -> str:
        return f"{_num_str_to_words(m.group(1))} rupees"
    seg = re.sub(r"(?:₹|Rs\.?\s*|INR\s*)(\d[\d,]*(?:\.\d+)?)\b", _rupee, seg)
    seg = re.sub(r"\$(\d[\d,]*(?:\.\d+)?)\b", lambda m: f"{_num_str_to_words(m.group(1))} dollars", seg)

    # Percentages: 84.6% -> eighty-four point six percent
    seg = re.sub(r"\b(\d[\d,]*(?:\.\d+)?)%", lambda m: f"{_num_str_to_words(m.group(1))} percent", seg)

    # Ordinals: 1st, 2nd, 3rd, 28th -> first, second, third, twenty-eighth
    seg = re.sub(r"\b(\d{1,3})(?:st|nd|rd|th)\b", lambda m: _ordinal_to_words(int(m.group(1))), seg, flags=re.I)

    # Standalone 4-digit years (ALWAYS normalize even in mixed Indic text so 2026 != '2 0 2 6')
    seg = re.sub(r"\b(19\d\d|20\d\d)\b", lambda m: _year_to_words(int(m.group(1))), seg)

    # General numbers/decimals (up to 999,999) when text is predominantly Latin/English
    indic_chars = sum(1 for ch in seg if 0x0900 <= ord(ch) <= 0x0D7F)
    if indic_chars < max(3, len(seg) * 0.2):
        def _gen_num(m: re.Match) -> str:
            raw = m.group(1)
            clean_n = raw.replace(",", "")
            if "." not in clean_n and len(clean_n) > 6:
                return raw  # leave phone/account IDs untouched
            return _num_str_to_words(raw)
        seg = re.sub(r"\b(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\b", _gen_num, seg)

    return seg


def sanitize_for_tts(text: str) -> str:
    """Remove malformed/unsupported stage directions, closed sound tags, and
    Markdown, and calibrate years/dates/numbers into natural spoken words while
    preserving the 12 official expression tags verbatim."""
    text = _NOT_MARKS.sub("", _BAD_SOUND_CLOSE.sub("", text))
    # Whatever else looks like a tag would be read out: "less than neutral".
    text = re.sub(r"</?[A-Za-z][\w-]{0,20}>", lambda m: m.group() if MARKS.fullmatch(m.group()) else "", text)
    text = _BAD_STAGE_DIR.sub("", text)
    # Split on valid MARKS so tags like <happy> and [LAUGH] stay 100% untouched
    out: list[str] = []
    pos = 0
    for m in MARKS.finditer(text):
        if m.start() > pos:
            out.append(_normalize_plain_segment(text[pos:m.start()]))
        out.append(m.group(0))
        pos = m.end()
    if pos < len(text):
        out.append(_normalize_plain_segment(text[pos:]))
    return re.sub(r"\s+", " ", "".join(out)).strip()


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
    return _NOT_MARKS.sub("", MARKS.sub("", text))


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
        self._now = ""              # the reply still being written

    def writing(self, marked: str) -> None:
        self._now = marked if MARKS.search(marked) else ""

    def remember(self, marked: str) -> None:
        self._now = ""
        if MARKS.search(marked):
            self._marked[_key(marked)] = marked
            while len(self._marked) > self._most:
                del self._marked[next(iter(self._marked))]

    def acted(self, text: str) -> str:
        key = _key(text)
        if key in self._marked:
            return self._marked[key]
        # Support sentence-chunked streaming: locate this chunk inside recent replies
        for marked in (self._now, *reversed(tuple(self._marked.values()))):
            if not marked:
                continue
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
