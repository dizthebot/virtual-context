"""Finding untagged work must not read the conversation's tagged history.

Every request asks whether a complete, untagged turn group exists. The
query aggregated every group of the conversation and tested each row's text
before discarding the tagged groups, so its cost grew with the whole
history and it ran while holding the conversation's lifecycle lock.

Skipped unless a Postgres DSN is configured. The fleet runs serially.
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import uuid

import pytest

from tests.pg_helpers import pg_dsn, pg_test_conn

pytestmark = pytest.mark.skipif(not pg_dsn(), reason="requires a Postgres DSN")

TAGGED_AT = "2026-01-01T00:00:00+00:00"


@pytest.fixture()
def conv():
    from virtual_context.storage.postgres import PostgresStore

    conversation_id = f"untagged-scan-{uuid.uuid4()}"
    store = PostgresStore(pg_dsn())
    store.upsert_conversation(tenant_id="t", conversation_id=conversation_id)
    with pg_test_conn() as conn:
        conn.execute(
            """INSERT INTO conversation_lifecycle (conversation_id, generation, deleted, updated_at)
               VALUES (%s, 0, FALSE, %s) ON CONFLICT (conversation_id) DO NOTHING""",
            (conversation_id, TAGGED_AT),
        )
    yield conversation_id, store
    with pg_test_conn() as conn:
        for table in ("ingestion_episode", "canonical_turns", "conversation_lifecycle", "conversations"):
            conn.execute(f"DELETE FROM {table} WHERE conversation_id = %s", (conversation_id,))


def _row(store, conversation_id, n, group, user, assistant, *, tagged):
    store.save_canonical_turn(
        conversation_id, n, user, assistant,
        canonical_turn_id=str(uuid.uuid4()), sort_key=float((n + 1) * 1000),
        turn_hash=f"h{n}", turn_group_number=group,
        tagged_at=TAGGED_AT if tagged else None,
    )


def _history(store, conversation_id, groups=40):
    """Tagged history: one user row and one assistant row per group."""
    for group in range(groups):
        _row(store, conversation_id, group * 2, group, f"question {group}", "", tagged=True)
        _row(store, conversation_id, group * 2 + 1, group, "", f"answer {group}", tagged=True)
    return groups


def _epoch(store, conversation_id):
    return int(store.get_lifecycle_epoch(conversation_id))


def _has(store, conversation_id):
    return store.has_complete_untagged_canonical_group(
        conversation_id=conversation_id, expected_lifecycle_epoch=_epoch(store, conversation_id),
    )


def _groups(store, conversation_id):
    batch = store.iter_complete_untagged_canonical_groups(
        conversation_id=conversation_id, expected_lifecycle_epoch=_epoch(store, conversation_id),
    )
    return [sorted({row.turn_group_number for row in group}) for group in batch]


@pytest.mark.regression("BUG-150")
def test_fully_tagged_history_holds_no_untagged_work(conv):
    conversation_id, store = conv
    _history(store, conversation_id)
    assert _has(store, conversation_id) is False
    assert _groups(store, conversation_id) == []


@pytest.mark.regression("BUG-150")
def test_a_complete_untagged_group_is_found_behind_tagged_history(conv):
    conversation_id, store = conv
    last = _history(store, conversation_id)
    _row(store, conversation_id, 900, last, "new question", "", tagged=False)
    _row(store, conversation_id, 901, last, "", "new answer", tagged=False)
    assert _has(store, conversation_id) is True
    assert _groups(store, conversation_id) == [[last]]


@pytest.mark.regression("BUG-150")
def test_a_group_whose_other_half_is_already_tagged_is_still_complete(conv):
    """The group is judged on all of its rows, not only the untagged ones."""
    conversation_id, store = conv
    last = _history(store, conversation_id)
    _row(store, conversation_id, 900, last, "new question", "", tagged=True)
    _row(store, conversation_id, 901, last, "", "new answer", tagged=False)
    assert _has(store, conversation_id) is True
    assert _groups(store, conversation_id) == [[last]]


@pytest.mark.regression("BUG-150")
def test_a_trailing_user_half_alone_is_not_work_yet(conv):
    conversation_id, store = conv
    last = _history(store, conversation_id)
    _row(store, conversation_id, 900, last, "question still being answered", "", tagged=False)
    assert _has(store, conversation_id) is False
    assert _groups(store, conversation_id) == []


@pytest.mark.regression("BUG-150")
def test_an_earlier_one_sided_group_is_terminal_work(conv):
    conversation_id, store = conv
    last = _history(store, conversation_id)
    _row(store, conversation_id, 900, last, "orphaned question", "", tagged=False)
    _row(store, conversation_id, 902, last + 1, "later question", "", tagged=True)
    _row(store, conversation_id, 903, last + 1, "", "later answer", tagged=True)
    assert _has(store, conversation_id) is True
    assert _groups(store, conversation_id) == [[last]]


@pytest.mark.regression("BUG-150")
def test_claiming_finds_the_untagged_group(conv):
    conversation_id, store = conv
    last = _history(store, conversation_id)
    assert store.claim_ingestion_for_complete_group(
        conversation_id=conversation_id, lifecycle_epoch=_epoch(store, conversation_id),
        worker_id="w", raw_payload_entries=1, lease_ttl_s=60.0,
    ) == "no-work"
    _row(store, conversation_id, 900, last, "new question", "", tagged=False)
    _row(store, conversation_id, 901, last, "", "new answer", tagged=False)
    assert store.claim_ingestion_for_complete_group(
        conversation_id=conversation_id, lifecycle_epoch=_epoch(store, conversation_id),
        worker_id="w", raw_payload_entries=1, lease_ttl_s=60.0,
    ) not in ("no-work", "stale")
