"""Sarvam-30B on this machine, as an OVAT model provider.

OVAT's own in-process provider cannot call tools. This one writes Sarvam's
prompt format, reads its tool calls back, and runs the model with OpenVINO
GenAI. Nothing here uses the network.
"""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from ovat.providers.base import MAX_CALLS_PER_REPLY, LLMProvider
from ovat.providers.llm_ovms import _StreamFunction, _StreamToolCall

# The model sometimes ends its turn without closing the last call.
CALL = re.compile(r"<tool_call>\s*([\w.-]+)\s*(.*?)"
                  r"(?:</tool_call>|<\|end_of_turn\|>|$)", re.S)
ARGUMENT = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>",
                      re.S)


def load_template(model_dir: Path):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda value, ensure_ascii=False: json.dumps(
        value, ensure_ascii=ensure_ascii)
    return env.from_string(
        (Path(model_dir) / "chat_template.jinja").read_text(encoding="utf-8"))


def messages_for_prompt(messages: list[dict]) -> list[dict]:
    """Keep full history when choosing tools, but drop earlier turns when
    writing the spoken reply after a tool call.

    Sarvam-30B (both this INT4 OpenVINO IR and the official Q4_K_M GGUF)
    otherwise copies earlier assistant replies verbatim before answering.
    """
    if not messages or messages[-1].get("role") != "tool":
        return messages
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"),
                    default=0)
    head = messages[:1] if messages[0].get("role") == "system" else []
    if last_user == 0 or (head and last_user == 1):
        return messages
    return [*head, *messages[last_user:]]


def render(template, messages: list[dict], tools: list[dict] | None) -> str:
    """The prompt for these messages, ready for the model to answer."""
    ready = []
    for message in messages_for_prompt(messages):
        if message.get("tool_calls"):
            # OVAT keeps arguments as JSON text; the template wants the object
            message = {**message, "tool_calls": [
                {"function": {"name": c["function"]["name"], "arguments":
                              json.loads(c["function"]["arguments"] or "{}")}}
                for c in message["tool_calls"]]}
        ready.append(message)
    # Without thinking the template opens the reply with an empty thought. The
    # model's own <|nothink|> tag alone does not stop it from reasoning aloud.
    return template.render(messages=ready, tools=tools, enable_thinking=False,
                           add_generation_prompt=True)


def _argument(text: str, kind: str | None):
    if kind == "string":
        return text
    try:
        return json.loads(text)
    except ValueError:
        return text


def parse(reply: str, tools: list[dict] | None) -> tuple[str | None, list]:
    """(what it says, the tool calls it makes)."""
    kinds = {t["function"]["name"]: t["function"].get("parameters", {})
             .get("properties", {}) for t in tools or ()}
    calls = []
    for name, body in CALL.findall(reply)[:MAX_CALLS_PER_REPLY]:
        types = kinds.get(name, {})
        arguments = {key.strip(): _argument(value, types.get(key.strip(), {})
                                            .get("type"))
                     for key, value in ARGUMENT.findall(body)}
        calls.append(_StreamToolCall(
            id=f"call_{uuid.uuid4().hex[:24]}",
            function=_StreamFunction(name, json.dumps(arguments,
                                                      ensure_ascii=False))))
    said = CALL.sub("", reply)
    said = re.sub(r"<think>.*?(</think>|$)", "", said, flags=re.S)
    said = re.sub(r"<\|[a-z_]+\|>", "", said).strip()
    return said or None, calls


class LocalSarvam(LLMProvider):
    def __init__(self, model_dir: Path | str, device: str = "CPU",
                 max_tokens: int = 256, cache_gb: int = 1):
        import openvino_genai as genai
        self._genai = genai
        self.model_dir, self.device = Path(model_dir), device
        self.max_tokens = max_tokens
        # Keeps the part of the prompt that did not change since the last turn
        # (instructions, tools, history), which is most of it.
        scheduler = genai.SchedulerConfig()
        scheduler.enable_prefix_caching = True
        scheduler.cache_size = cache_gb
        self.pipe = genai.LLMPipeline(str(model_dir), device,
                                      scheduler_config=scheduler)
        self.tokenizer = self.pipe.get_tokenizer()
        self.template = load_template(self.model_dir)
        self.last_metrics: dict = {}

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             on_token=None) -> dict:
        prompt = self.tokenizer.encode(render(self.template, messages, tools),
                                       add_special_tokens=False)
        config = self._genai.GenerationConfig()
        config.max_new_tokens = self.max_tokens
        config.do_sample = False
        config.eos_token_id = self.tokenizer.get_eos_token_id()
        result = self.pipe.generate(prompt, config)
        tokens = list(result.tokens[0])
        reply = self.tokenizer.decode(tokens, skip_special_tokens=False)
        metrics = result.perf_metrics
        self.last_metrics = {
            "prompt_tokens": int(prompt.input_ids.shape[1]),
            "completion_tokens": len(tokens),
            "first_token_s": round(metrics.get_ttft().mean / 1000, 2),
            "tokens_per_s": round(metrics.get_throughput().mean, 1)}
        said, calls = parse(reply, tools)
        if said and on_token is not None and not calls:
            on_token(said)
        cut = len(tokens) >= self.max_tokens
        return {"finish_reason": ("tool_calls" if calls else
                                  "length" if cut else "stop"),
                "content": said, "tool_calls": calls or None,
                "usage": {k: self.last_metrics[k]
                          for k in ("prompt_tokens", "completion_tokens")},
                "raw": None}
