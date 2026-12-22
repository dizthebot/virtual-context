"""Shared caches must outlive, and agree across, the processes that read them.

Two failures of the same kind. A tag embedding that every request reads was
answered from process memory, so its shared copy expired a day after it was
written and the next process without a copy recomputed thousands of them
inside one request. And a process that had loaded a conversation's tag
statistics kept that copy for its whole life, so processes serving the same
conversation disagreed about its vocabulary.
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import pytest

from virtual_context.proxy import session_state
from virtual_context.proxy.session_state import SessionStateProvider
from virtual_context.types import TagStats


class _Pipeline:
    def __init__(self, redis):
        self._redis, self._calls = redis, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __getattr__(self, name):
        def queue(*args, **kwargs):
            self._calls.append((name, args, kwargs))
            return self
        return queue

    def execute(self):
        calls, self._calls = self._calls, []
        return [getattr(self._redis, name)(*args, **kwargs) for name, args, kwargs in calls]


class _Redis:
    """Just enough of Redis to show what expires and what a process reads."""

    def __init__(self):
        self.data: dict[str, bytes] = {}
        self.ttl_of: dict[str, int] = {}
        self.reads: list[str] = []

    def pipeline(self):
        return _Pipeline(self)

    def get(self, key):
        self.reads.append(key)
        return self.data.get(key)

    def mget(self, keys):
        self.reads.extend(keys)
        return [self.data.get(key) for key in keys]

    def set(self, key, value, ex=None):
        self.data[key] = value if isinstance(value, bytes) else str(value).encode()
        if ex is not None:
            self.ttl_of[key] = ex
        return True

    def exists(self, key):
        return int(key in self.data)

    def expire(self, key, ttl):
        if key not in self.data:
            return 0
        self.ttl_of[key] = ttl
        return 1

    def incr(self, key):
        value = int(self.data.get(key, b"0")) + 1
        self.data[key] = str(value).encode()
        return value

    def delete(self, key):
        return int(self.data.pop(key, None) is not None)

    def expire_everything_matching(self, prefix):
        for key in [k for k in self.data if k.startswith(prefix)]:
            del self.data[key]


@pytest.fixture(autouse=True)
def _fresh_process():
    session_state._PROCESS_TAG_VECTOR_CACHE.clear()
    session_state._PROCESS_TAG_VECTOR_CONFIRMED.clear()
    yield
    session_state._PROCESS_TAG_VECTOR_CACHE.clear()
    session_state._PROCESS_TAG_VECTOR_CONFIRMED.clear()


def _another_process():
    """What a different worker holds: nothing in memory."""
    session_state._PROCESS_TAG_VECTOR_CACHE.clear()
    session_state._PROCESS_TAG_VECTOR_CONFIRMED.clear()


VOCAB = {f"tag-{i}": [float(i), 1.0] for i in range(50)}


@pytest.mark.regression("BUG-146")
def test_a_vocabulary_read_from_memory_is_restored_after_its_shared_copy_expires(monkeypatch):
    redis = _Redis()
    provider = SessionStateProvider(redis_client=redis)
    provider.save_tag_embeddings("m", VOCAB)

    # A day later the shared copy is gone, but this process still answers
    # every request from memory.
    redis.expire_everything_matching("vc:tag_embedding:")
    clock = [1_000_000.0]
    monkeypatch.setattr(session_state.time, "monotonic", lambda: clock[0])
    assert len(provider.load_tag_embeddings("m", list(VOCAB))) == len(VOCAB)

    _another_process()
    loaded = SessionStateProvider(redis_client=redis).load_tag_embeddings("m", list(VOCAB))
    assert len(loaded) == len(VOCAB), "another process had to recompute the vocabulary"


@pytest.mark.regression("BUG-146")
def test_reading_a_vocabulary_pushes_its_shared_expiry_out(monkeypatch):
    redis = _Redis()
    provider = SessionStateProvider(redis_client=redis)
    provider.save_tag_embeddings("m", VOCAB)
    keys = [k for k in redis.data if k.startswith("vc:tag_embedding:")]
    assert all(redis.ttl_of[k] >= 7 * 24 * 3600 for k in keys), "a day is shorter than a quiet weekend"

    for key in keys:
        redis.ttl_of[key] = 60  # about to expire
    clock = [1_000_000.0]
    monkeypatch.setattr(session_state.time, "monotonic", lambda: clock[0])
    provider.load_tag_embeddings("m", list(VOCAB))
    assert all(redis.ttl_of[k] == provider._TAG_EMBEDDING_CACHE_TTL_SECONDS for k in keys)

    # Within the refresh interval a read costs no shared round trip at all.
    for key in keys:
        redis.ttl_of[key] = 60
    clock[0] += provider._TAG_EMBEDDING_REFRESH_SECONDS / 2
    provider.load_tag_embeddings("m", list(VOCAB))
    assert all(redis.ttl_of[k] == 60 for k in keys)
    clock[0] += provider._TAG_EMBEDDING_REFRESH_SECONDS
    provider.load_tag_embeddings("m", list(VOCAB))
    assert all(redis.ttl_of[k] == provider._TAG_EMBEDDING_CACHE_TTL_SECONDS for k in keys)


@pytest.mark.regression("BUG-146")
def test_a_vocabulary_loaded_from_shared_state_has_its_expiry_pushed_out():
    redis = _Redis()
    SessionStateProvider(redis_client=redis).save_tag_embeddings("m", VOCAB)
    keys = [k for k in redis.data if k.startswith("vc:tag_embedding:")]
    for key in keys:
        redis.ttl_of[key] = 60

    _another_process()
    SessionStateProvider(redis_client=redis).load_tag_embeddings("m", list(VOCAB))
    assert all(redis.ttl_of[k] > 60 for k in keys)


@pytest.mark.regression("BUG-146")
def test_two_large_vocabularies_stay_resident_in_one_process():
    provider = SessionStateProvider(redis_client=_Redis())
    provider.save_tag_embeddings("m", {f"a-{i}": [1.0] for i in range(9712)})
    provider.save_tag_embeddings("m", {f"b-{i}": [1.0] for i in range(6631)})
    cache = provider._runtime_tag_cache("m")
    assert "a-0" in cache and "b-0" in cache


def _stats(*names):
    return [TagStats(tag=name, usage_count=1, total_full_tokens=0, total_summary_tokens=0) for name in names]


@pytest.mark.regression("BUG-147")
def test_every_process_reads_the_snapshot_another_process_saved():
    redis = _Redis()
    worker_a = SessionStateProvider(redis_client=redis)
    worker_b = SessionStateProvider(redis_client=redis)
    worker_a.save_tag_stats_snapshot("c", _stats("old"))
    assert [t.tag for t in worker_b.load_tag_stats_snapshot("c")] == ["old"]

    worker_a.save_tag_stats_snapshot("c", _stats("old", "new"))
    assert [t.tag for t in worker_b.load_tag_stats_snapshot("c")] == ["old", "new"], (
        "a process kept its own copy after another process saved a newer snapshot"
    )


@pytest.mark.regression("BUG-147")
def test_an_expired_snapshot_is_not_served_from_a_process_copy():
    redis = _Redis()
    worker = SessionStateProvider(redis_client=redis)
    worker.save_tag_stats_snapshot("c", _stats("old"))
    assert worker.load_tag_stats_snapshot("c") is not None

    redis.expire_everything_matching("vc:tag_stats:c")
    assert worker.load_tag_stats_snapshot("c") is None, "the caller never rebuilds a snapshot it is still handed"


@pytest.mark.regression("BUG-147")
def test_an_unchanged_snapshot_is_not_fetched_again():
    redis = _Redis()
    worker = SessionStateProvider(redis_client=redis)
    worker.save_tag_stats_snapshot("c", _stats("old"))
    worker.load_tag_stats_snapshot("c")
    redis.reads.clear()
    assert [t.tag for t in worker.load_tag_stats_snapshot("c")] == ["old"]
    assert "vc:tag_stats:c" not in redis.reads


@pytest.mark.regression("BUG-147")
def test_deleting_a_snapshot_reaches_every_process():
    redis = _Redis()
    worker_a = SessionStateProvider(redis_client=redis)
    worker_b = SessionStateProvider(redis_client=redis)
    worker_a.save_tag_stats_snapshot("c", _stats("old"))
    worker_b.load_tag_stats_snapshot("c")
    worker_a.delete_tag_stats_snapshot("c")
    assert worker_b.load_tag_stats_snapshot("c") is None
