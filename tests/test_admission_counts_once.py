"""Admission must not tokenize a payload that was already counted."""
from __future__ import annotations

import copy

import pytest

from virtual_context.proxy.formats import get_format
from virtual_context.proxy.message_filter import PayloadBudgetExceeded, admit_provider_payload


def _fmt():
    fmt = copy.copy(get_format("openai_responses"))
    fmt.counted = 0
    original = fmt.estimate_payload_tokens

    def counting(body):
        fmt.counted += 1
        return original(body)

    fmt.estimate_payload_tokens = counting
    return fmt, original


def _body(turns=6):
    items = []
    for n in range(turns):
        items.append({"type": "message", "role": "user", "content": [{"type": "input_text", "text": f"question {n} " * 40}]})
        items.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": f"answer {n} " * 40}]})
    return {"model": "m", "input": items}


@pytest.mark.regression("PROXY-045")
def test_a_payload_counted_well_inside_the_limit_is_admitted_without_recounting():
    fmt, original = _fmt()
    body = _body()
    total = original(body)
    assert admit_provider_payload(body, total * 10, fmt, known_tokens=total) == (body, 0)
    assert fmt.counted == 0


@pytest.mark.regression("PROXY-045")
def test_a_known_count_close_to_the_limit_is_checked_again():
    fmt, original = _fmt()
    body = _body()
    total = original(body)
    limit = total + fmt.output_token_allowance(body) + 10
    assert admit_provider_payload(body, limit, fmt, known_tokens=total) == (body, 0)
    assert fmt.counted == 1


@pytest.mark.regression("PROXY-045")
def test_an_uncounted_payload_that_fits_is_counted_once():
    fmt, original = _fmt()
    body = _body()
    assert admit_provider_payload(body, original(body) * 10, fmt) == (body, 0)
    assert fmt.counted == 1


@pytest.mark.regression("PROXY-045")
def test_a_wrong_known_count_cannot_admit_an_oversized_payload_past_the_headroom():
    fmt, original = _fmt()
    body = _body(turns=2)
    total = original(body)
    limit = fmt.output_token_allowance(body) + total // 4
    with pytest.raises(PayloadBudgetExceeded):
        admit_provider_payload(body, limit, fmt, known_tokens=total)
