"""A turn's tool round trips reuse the context its first request assembled."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from virtual_context.core.retrieval_assembler import RetrievalAssembler
from virtual_context.proxy import turn_context_pin
from virtual_context.types import AssembledContext, Message


class _Memo:
    def __init__(self):
        self.saved: dict[tuple[str, str], dict] = {}

    def load_retrieval_memo(self, conversation_id, key):
        return self.saved.get((conversation_id, key))

    def save_retrieval_memo(self, conversation_id, key, payload, **_):
        self.saved[(conversation_id, key)] = payload


def _engine(*, compacted=10, working_set=None, epoch=1):
    return SimpleNamespace(
        _engine_state=SimpleNamespace(compacted_prefix_messages=compacted, lifecycle_epoch=epoch),
        _paging=SimpleNamespace(working_set=working_set or {}),
        config=SimpleNamespace(context_window=200000),
    )


def _key(message="what did we decide?", **kw):
    engine = kw.pop("engine", None) or _engine()
    return turn_context_pin.pin_key(
        user_message=message, user_raw_content=[{"type": "input_text", "text": message}],
        model_name=kw.pop("model_name", "m"), engine=engine,
        request_roles=kw.pop("request_roles", None), speaker_context=kw.pop("speaker_context", None),
    )


def _assembled(**kw):
    base = dict(
        prepend_text="<virtual-context>summary</virtual-context>", matched_tags=["planning"],
        budget_breakdown={"tags": 12}, retrieval_metadata={"memo": "miss"},
        retrieval_scores={"planning": 0.5}, presented_segment_refs={"seg-1"},
        tag_sections={"planning": "summary"}, total_tokens=12,
    )
    base.update(kw)
    return AssembledContext(**base)


@pytest.mark.regression("PROXY-044")
def test_a_later_request_of_the_turn_gets_the_same_context_byte_for_byte():
    memo = _Memo()
    assert turn_context_pin.save(memo, "conv", _key(), _assembled()) is True
    reused = turn_context_pin.load(memo, "conv", _key())
    assert reused.prepend_text == "<virtual-context>summary</virtual-context>"
    assert reused.matched_tags == ["planning"]
    assert reused.presented_segment_refs == {"seg-1"}
    assert reused.budget_breakdown == {"tags": 12}
    assert reused.retrieval_metadata["turn_pin"] == "hit"


@pytest.mark.regression("PROXY-044")
@pytest.mark.parametrize("change", [
    {"message": "a different question"},
    {"model_name": "another-model"},
    {"engine": _engine(compacted=14)},
    {"engine": _engine(epoch=2)},
    {"engine": _engine(working_set={"planning": SimpleNamespace(depth=SimpleNamespace(value="full"))})},
    {"speaker_context": "another requester"},
    {"request_roles": "another audience"},
])
def test_anything_that_should_change_the_context_gets_its_own_pin(change):
    assert _key(**change) != _key()


@pytest.mark.regression("PROXY-044")
def test_pins_never_cross_conversations():
    memo = _Memo()
    turn_context_pin.save(memo, "conv-a", _key(), _assembled())
    assert turn_context_pin.load(memo, "conv-b", _key()) is None


@pytest.mark.regression("PROXY-044")
@pytest.mark.parametrize("unshareable", [
    {"prepend_text": ""},
    {"matched_tags": ["_general"]},
    {"matched_tags": []},
    {"speaker_roster_snapshot": object()},
    {"speaker_roster_text": "<speakers>...</speakers>"},
    {"recent_conversation_messages": [Message(role="user", content="mine")]},
])
def test_request_bound_or_empty_context_is_not_pinned(unshareable):
    memo = _Memo()
    assert turn_context_pin.save(memo, "conv", _key(), _assembled(**unshareable)) is False
    assert memo.saved == {}


@pytest.mark.regression("PROXY-044")
def test_an_entry_from_another_format_version_is_ignored():
    memo = _Memo()
    turn_context_pin.save(memo, "conv", _key(), _assembled())
    memo.saved[("conv", _key())]["v"] = 999
    assert turn_context_pin.load(memo, "conv", _key()) is None


def _retrieval():
    retrieval = RetrievalAssembler.__new__(RetrievalAssembler)
    retrieval._last_reassembly_snapshot = ("stale turn",)
    retrieval._last_retrieval_result = "stale"
    retrieval._last_conversation_history = ["stale"]
    retrieval._presented_segment_refs = {"old"}
    retrieval._deferred_inbound = None
    return retrieval


@pytest.mark.regression("PROXY-044")
def test_a_reused_context_never_leaves_another_turns_retrieval_behind():
    retrieval = _retrieval()
    retrieval.defer_inbound("q", [Message(role="user", content="q")], "m", presented_segment_refs={"seg-1"})
    assert retrieval._last_reassembly_snapshot is None
    assert retrieval._last_retrieval_result is None
    assert retrieval._presented_segment_refs == {"seg-1"}


@pytest.mark.regression("PROXY-044")
def test_a_memory_tool_gets_a_real_assembly_on_first_need():
    retrieval = _retrieval()
    calls = []

    def on_message_inbound(message, history, model_name, max_context_tokens, *, request_roles, speaker_context):
        calls.append((message, model_name))
        retrieval._deferred_inbound = None
        retrieval._last_reassembly_snapshot = ("fresh",)

    retrieval.on_message_inbound = on_message_inbound
    retrieval.defer_inbound("q", [Message(role="user", content="q")], "m")
    assert calls == []
    assert retrieval._current_reassembly_snapshot() == ("fresh",)
    assert retrieval._current_reassembly_snapshot() == ("fresh",)
    assert calls == [("q", "m")]


@pytest.mark.regression("PROXY-044")
def test_a_context_that_only_echoes_the_callers_speaker_context_is_pinned():
    """Assembly hands the caller's own speaker context back whenever no roster is built."""
    memo = _Memo()
    assert turn_context_pin.save(memo, "conv", _key(), _assembled(speaker_context=object())) is True
    assert turn_context_pin.load(memo, "conv", _key()).speaker_context is None
