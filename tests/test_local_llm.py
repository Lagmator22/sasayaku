"""Sarvam-30B's prompt format and tool calls. The model itself is not loaded."""
import json
from pathlib import Path

from sarvam_voice.local_llm import load_template, parse, render

TOOLS = [{"type": "function", "function": {
    "name": "add_todos", "description": "काम सहेजें", "parameters": {
        "type": "object", "properties": {
            "items": {"type": "array", "items": {"type": "string"}},
            "note": {"type": "string"}}}}}]
# Copied from a real Sarvam-30B reply.
REPLY = ('\n<tool_call>add_todos\n<arg_key>items</arg_key>\n<arg_value>["दूध और '
         'सब्ज़ी लाना", "बिजली का बिल भरना"]</arg_value>\n</tool_call><|end_of_turn|>')


def test_a_tool_call_is_read():
    said, calls = parse(REPLY, TOOLS)
    assert said is None and calls[0].function.name == "add_todos"
    assert json.loads(calls[0].function.arguments) == {
        "items": ["दूध और सब्ज़ी लाना", "बिजली का बिल भरना"]}


def test_a_call_that_was_not_closed_is_still_read():
    for reply in ("<tool_call>list_tasks<|end_of_turn|>", "<tool_call>list_tasks\n"):
        said, calls = parse(reply, None)
        assert said is None and calls[0].function.name == "list_tasks"
        assert calls[0].function.arguments == "{}"


def test_text_arguments_stay_text():
    _, calls = parse("<tool_call>add_todos\n<arg_key>note</arg_key>\n"
                     "<arg_value>2026</arg_value>\n</tool_call>", TOOLS)
    assert json.loads(calls[0].function.arguments) == {"note": "2026"}


def test_thoughts_and_markers_are_not_spoken():
    assert parse("<think>hmm</think>\nठीक है।<|end_of_turn|>", None) == ("ठीक है।", [])
    assert parse("<think>never finished", None) == (None, [])


def test_the_prompt_has_the_tools_history_and_an_empty_thought():
    template = load_template(Path(__file__).parent.parent / "convert")
    text = render(template, [
        {"role": "system", "content": "मदद करो"},
        {"role": "user", "content": "दूध लाना है"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c", "type": "function", "function": {
                "name": "add_todos", "arguments": '{"items": ["दूध"]}'}}]},
        {"role": "tool", "tool_call_id": "c", "content": "Saved"}], TOOLS)
    assert text.startswith("[@BOS@]\n<|start_of_turn|><|tool_declare|>\n<tools>\n{")
    assert '"काम सहेजें"' in text and "<tool_call>add_todos" in text
    assert '<arg_value>["दूध"]</arg_value>' in text
    assert "<tool_response>\nSaved\n</tool_response>" in text
    assert text.endswith("<|start_of_turn|><|assistant|>\n<think></think>\n")


def test_earlier_turns_are_dropped_when_replying_after_a_tool():
    template = load_template(Path(__file__).parent.parent / "convert")
    history = [
        {"role": "system", "content": "मदद करो"},
        {"role": "user", "content": "माँ को फ़ोन याद दिलाना"},
        {"role": "assistant", "content": "पुराना जवाब"},
        {"role": "user", "content": "दूध लाना है"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c", "type": "function", "function": {
                "name": "add_todos", "arguments": '{"items": ["दूध"]}'}}]},
        {"role": "tool", "tool_call_id": "c", "content": "Saved"},
    ]
    after_tool = render(template, history, TOOLS)
    assert "मदद करो" in after_tool
    assert "पुराना जवाब" not in after_tool
    assert "दूध लाना है" in after_tool
    assert "<tool_response>\nSaved\n</tool_response>" in after_tool

    # When picking the next tool on a new user message, keep full history.
    new_user = render(template, [*history, {"role": "assistant", "content": "नया"},
                                 {"role": "user", "content": "हो गया"}], TOOLS)
    assert "पुराना जवाब" in new_user
    assert "हो गया" in new_user
