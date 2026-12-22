"""Host-repeated history is removed the same way on every request.

A group chat host attaches the running chat history to every user message.
Left to budget enforcement, the repeats were cut only over budget and by a
different amount on each request, so earlier messages changed between the
calls of one turn and the provider's prompt cache stopped at the first
changed message.
"""
from __future__ import annotations

import copy

import pytest

from virtual_context.proxy.formats import get_format
from virtual_context.proxy.message_filter import drop_text_repeated_later

FMT = get_format("openai_responses")
HISTORY = [f"#session:{i:04d} someone said: " + f"history line {i} " * 8 for i in range(300)]


def _user(text):
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


def _envelope(n, question):
    return _user("\n".join([f"[conversation info: message_id={n}]", *HISTORY[: 250 + n], question]))


def _tool(n):
    call = f"call_{n}"
    return [
        {"type": "function_call", "call_id": call, "name": "exec", "arguments": "{}"},
        {"type": "function_call_output", "call_id": call, "output": f"output {n} " * 50},
    ]


def _body(turns=4, tool_calls=0):
    items = [{"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "policy\n" + "\n".join(HISTORY)}]}]
    for n in range(turns):
        items.append(_envelope(n, f"question {n}"))
        if n < turns - 1:
            items.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": f"answer {n}"}]})
    for n in range(tool_calls):
        items += _tool(n)
    return {"model": "m", "input": items}


def _apply(body):
    out = copy.deepcopy(body)
    drop_text_repeated_later(out, FMT)
    return out


def _text(item):
    return item["content"][0]["text"]


def _users(body):
    return [item for item in body["input"] if item.get("role") == "user"]


@pytest.mark.regression("PROXY-046")
def test_only_the_newest_message_keeps_the_repeated_history():
    body = _body()
    out = _apply(body)
    before, after = _users(body), _users(out)
    assert after[-1] == before[-1], "the newest message was touched"
    for n, (original, sent) in enumerate(zip(before[:-1], after[:-1])):
        assert len(_text(sent)) < len(_text(original)) // 10
        assert f"question {n}" in _text(sent), "the user's own words were lost"
        assert f"message_id={n}" in _text(sent)
        assert "repeated in a later message" in _text(sent)


@pytest.mark.regression("PROXY-046")
def test_nothing_is_lost():
    body = _body()
    out = _apply(body)
    kept = set()
    for item in _users(out):
        kept.update(_text(item).split("\n"))
    for item in _users(body):
        for line in _text(item).split("\n"):
            assert line in kept


@pytest.mark.regression("PROXY-046")
def test_a_turns_tool_calls_leave_every_earlier_message_as_it_was():
    first = _apply(_body(tool_calls=0))
    for calls in (1, 5, 12):
        later = _apply(_body(tool_calls=calls))
        assert later["input"][: len(first["input"])] == first["input"]


@pytest.mark.regression("PROXY-046")
def test_instructions_and_tool_outputs_are_never_reduced():
    body = _body(tool_calls=3)
    out = _apply(body)
    assert out["input"][0] == body["input"][0]
    assert [i for i in out["input"] if i.get("type") != "message"] == [i for i in body["input"] if i.get("type") != "message"]


@pytest.mark.regression("PROXY-046")
def test_a_payload_without_repeats_is_untouched():
    body = {"model": "m", "input": [_user(f"a distinct question number {n} " * 80) for n in range(4)]}
    out = copy.deepcopy(body)
    assert drop_text_repeated_later(out, FMT) == (0, 0)
    assert out == body
