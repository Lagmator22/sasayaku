"""The gateway OVAT's terminal app talks to, with both models faked."""
import json
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import pytest
from ovat.providers.llm_ovms import (OVMSLLMProvider, _StreamFunction,
                                     _StreamToolCall)

from sarvam_voice import server as web
from sarvam_voice.gateway import Gateway
from sarvam_voice.ledger import Ledger

ASK = [{"role": "system", "content": "Help."}, {"role": "user", "content": "नमस्ते"}]


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    seen = []

    def sarvam(request):
        seen.append(request)
        lines = [{"choices": [{"index": 0, "delta": {"content": "जी"},
                               "finish_reason": None}]},
                 {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                 {"choices": [], "usage": {"prompt_tokens": 1000,
                                           "completion_tokens": 100,
                                           "total_tokens": 1100}}]
        return httpx.Response(200, text="".join(
            f"data: {json.dumps(x)}\n\n" for x in lines) + "data: [DONE]\n\n")

    class Local:
        def chat(self, messages, tools=None):
            return {"content": None, "finish_reason": "tool_calls",
                    "tool_calls": [_StreamToolCall("c1", _StreamFunction(
                        "add_todos", '{"items": ["दूध"]}'))],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2}}

    ledger = Ledger(tmp_path / "log", cap=300)
    gate = Gateway("test-key", ledger, Local, httpx.Client(
        transport=httpx.MockTransport(sarvam)))
    http = ThreadingHTTPServer(("127.0.0.1", 0), web.make_handler(
        SimpleNamespace(ledger=ledger), gate))
    monkeypatch.setattr(web, "LOCAL_HOSTS", {f"127.0.0.1:{http.server_port}"})
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}", ledger, seen
    http.shutdown()


def ask(url, model):
    return OVMSLLMProvider(f"{url}/v3", model).chat(ASK, on_token=lambda t: None)


def test_ovat_reaches_the_cloud_model_and_it_is_paid_for(gateway):
    url, ledger, seen = gateway
    assert ask(url, "sarvam-105b")["content"] == "जी"
    assert seen[0].headers["authorization"] == "Bearer test-key"
    sent = json.loads(seen[0].content)
    assert "Current time in India" in sent["messages"][0]["content"]
    assert ledger.spent() == pytest.approx(0.0125)


def test_a_picture_goes_to_the_model_that_can_see(gateway):
    url, _, seen = gateway
    look = [{"role": "user", "content": [
        {"type": "text", "text": "क्या है?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}]
    OVMSLLMProvider(f"{url}/v3", "sarvam-105b").chat(look, on_token=lambda t: None)
    assert json.loads(seen[0].content)["model"] == "gemma4"


def test_ovat_gets_tool_calls_from_the_local_model_for_free(gateway):
    url, ledger, seen = gateway
    call = ask(url, "sarvam-30b")["tool_calls"][0]
    assert call.function.name == "add_todos"
    assert json.loads(call.function.arguments) == {"items": ["दूध"]}
    assert seen == [] and ledger.spent() == 0


def test_a_web_page_cannot_use_it(gateway):
    url, _, seen = gateway
    body = json.dumps({"model": "sarvam-105b", "messages": ASK})
    for headers in ({"Content-Type": "text/plain"},
                    {"Content-Type": "text/plain;x=json"},
                    {"Content-Type": "application/json",
                     "Origin": "https://evil.example"}):
        reply = httpx.post(f"{url}/v3/chat/completions", content=body,
                           headers=headers)
        assert reply.status_code == 403, headers
    assert seen == []
