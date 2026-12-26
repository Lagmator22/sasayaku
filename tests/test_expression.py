import json

import httpx
import pytest

from sarvam_voice.expression import Cleaner, Script, clean
from sarvam_voice.gateway import Gateway
from sarvam_voice.ledger import Ledger

MARKED = "<happy>वाह! [LAUGH] मज़ा आया!</happy> 2 < 3 [ok] <whisper>Shh.</whisper>"
PLAIN = "वाह! मज़ा आया! 2 < 3 [ok] Shh."


@pytest.mark.parametrize("size", [1, 2, 3, 7, 200])
def test_marks_never_reach_the_screen(size):
    cleaner = Cleaner()
    shown = "".join(cleaner.feed(MARKED[i:i + size])
                    for i in range(0, len(MARKED), size)) + cleaner.rest()
    assert shown == PLAIN and cleaner.marked == MARKED


def test_the_voice_gets_the_marks_back():
    script = Script()
    script.remember(MARKED)
    assert script.acted(f" {PLAIN}\n") == MARKED
    assert script.acted("Something else.") == "Something else."


def test_the_gateway_shows_clean_text_and_remembers_the_acting(tmp_path):
    pieces = [MARKED[i:i + 5] for i in range(0, len(MARKED), 5)]
    body = "".join("data: " + json.dumps({"choices": [
        {"index": 0, "delta": {"content": x}, "finish_reason": None}]}) + "\n\n"
        for x in pieces) + 'data: {"choices": [{"index": 0, "delta": {}, ' \
        '"finish_reason": "stop"}]}\n\ndata: [DONE]\n\n'
    asked = []

    def sarvam(request):
        asked.append(json.loads(request.content))
        return httpx.Response(200, text=body)
    script = Script()
    gate = Gateway("k", Ledger(tmp_path / "l"), script=script, client=httpx.Client(
        transport=httpx.MockTransport(sarvam)))
    out = b"".join(gate.chat({"model": "sarvam-105b", "messages": [
        {"role": "system", "content": "Help."}, {"role": "user", "content": "hi"}]}))
    shown = "".join(json.loads(x[5:])["choices"][0]["delta"].get("content", "")
                    for x in out.decode().split("\n\n")
                    if x and "[DONE]" not in x)
    assert shown == PLAIN == clean(MARKED)
    assert script.acted(shown) == MARKED
    assert "Your voice can act" in asked[0]["messages"][0]["content"]
