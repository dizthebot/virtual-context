"""One retrieved context per user turn.

A turn that uses tools reaches the proxy once per tool round trip. Each of
those requests carries the same user message, so retrieval answers the same
question every time, but small differences between requests and between
processes (which facts were curated, how a topic sample was ordered) made
the injected context differ from call to call. The injected context sits in
front of the turn's growing tool chain, so every difference also made the
provider re-read everything after it instead of using its prompt cache.

The first request of a turn stores the context it assembled; the turn's
later requests reuse it byte for byte from shared state, whichever process
serves them. The key covers everything that should change the context: the
user message, the working set a memory tool may have changed, the
compaction position, who is asking and the model. A pin is not stored when
the assembled context carries request-bound objects that cannot be shared
(a speaker roster snapshot, native replay messages) or when tagging found
nothing to retrieve on.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os

from ..types import AssembledContext

logger = logging.getLogger(__name__)

_FORMAT_VERSION = 1
_ENABLED = os.environ.get("VC_TURN_CONTEXT_PIN", "1").strip().lower() not in ("0", "false", "off", "no")


def enabled() -> bool:
    return _ENABLED


def _digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, default=repr).encode("utf-8"),
    ).hexdigest()


def _key_fields(*, user_message, user_raw_content, model_name, engine, request_roles, speaker_context) -> dict:
    state = getattr(engine, "_engine_state", None)
    paging = getattr(engine, "_paging", None)
    working_set = getattr(paging, "working_set", None) or {}
    try:
        depths = sorted(
            (str(tag), str(getattr(getattr(entry, "depth", None), "value", getattr(entry, "depth", ""))))
            for tag, entry in working_set.items()
        )
    except Exception:
        depths = [repr(working_set)]
    return {
        "v": _FORMAT_VERSION,
        "message": user_message,
        "raw": user_raw_content,
        "model": model_name,
        "working_set": depths,
        "compacted": int(getattr(state, "compacted_prefix_messages", 0) or 0),
        "epoch": int(getattr(state, "lifecycle_epoch", 0) or 0),
        "roles": repr(request_roles),
        "speaker": repr(speaker_context),
        "window": int(getattr(getattr(engine, "config", None), "context_window", 0) or 0),
    }


def pin_key(**fields) -> str:
    """Fingerprint of everything that should give a request its own context."""
    return "turnpin:" + _digest(_key_fields(**fields))[:40]


def pin_key_parts(**fields) -> str:
    """Short per-field fingerprints, so a miss shows which input changed."""
    return ",".join(f"{name}={_digest(value)[:6]}" for name, value in _key_fields(**fields).items())


def _shareable(assembled: AssembledContext) -> bool:
    if not assembled.prepend_text:
        return False
    # Without a roster the assembled context only echoes the caller's own
    # speaker context, which the caller keeps. A roster binds a snapshot id
    # minted for one request, and that cannot be handed to another.
    if assembled.speaker_roster_snapshot is not None or assembled.speaker_roster_text:
        return False
    if assembled.recent_conversation_messages:
        return False
    return any(tag != "_general" for tag in (assembled.matched_tags or []))


def save(provider, conversation_id: str, key: str, assembled: AssembledContext) -> bool:
    if not _shareable(assembled):
        return False
    try:
        payload = json.loads(json.dumps({
            "v": _FORMAT_VERSION,
            "prepend_text": assembled.prepend_text,
            "matched_tags": list(assembled.matched_tags or []),
            "budget_breakdown": dict(assembled.budget_breakdown or {}),
            "retrieval_metadata": dict(assembled.retrieval_metadata or {}),
            "retrieval_scores": dict(assembled.retrieval_scores or {}),
            "presented_segment_refs": sorted(assembled.presented_segment_refs or ()),
            "tag_sections": dict(assembled.tag_sections or {}),
            "total_tokens": int(assembled.total_tokens or 0),
            "tag_token_budget": int(assembled.tag_token_budget or 0),
            "tags_over_budget": int(assembled.tags_over_budget or 0),
            "facts_text": assembled.facts_text or "",
            "recent_conversation_text": assembled.recent_conversation_text or "",
        }, default=str))
        provider.save_retrieval_memo(conversation_id, key, payload)
        return True
    except Exception:
        logger.warning("TURN_CONTEXT_PIN save failed conv=%s", conversation_id, exc_info=True)
        return False


def load(provider, conversation_id: str, key: str) -> AssembledContext | None:
    try:
        payload = provider.load_retrieval_memo(conversation_id, key)
    except Exception:
        logger.warning("TURN_CONTEXT_PIN load failed conv=%s", conversation_id, exc_info=True)
        return None
    if not isinstance(payload, dict) or payload.get("v") != _FORMAT_VERSION:
        return None
    text = payload.get("prepend_text")
    if not isinstance(text, str) or not text:
        return None
    try:
        metadata = dict(payload.get("retrieval_metadata") or {})
        metadata["turn_pin"] = "hit"
        return AssembledContext(
            prepend_text=text,
            matched_tags=[str(t) for t in payload.get("matched_tags") or []],
            budget_breakdown={str(k): int(v) for k, v in (payload.get("budget_breakdown") or {}).items()},
            retrieval_metadata=metadata,
            retrieval_scores={str(k): float(v) for k, v in (payload.get("retrieval_scores") or {}).items()},
            presented_segment_refs={str(r) for r in payload.get("presented_segment_refs") or []},
            tag_sections={str(k): str(v) for k, v in (payload.get("tag_sections") or {}).items()},
            total_tokens=int(payload.get("total_tokens") or 0),
            tag_token_budget=int(payload.get("tag_token_budget") or 0),
            tags_over_budget=int(payload.get("tags_over_budget") or 0),
            facts_text=str(payload.get("facts_text") or ""),
            recent_conversation_text=str(payload.get("recent_conversation_text") or ""),
        )
    except Exception:
        logger.warning("TURN_CONTEXT_PIN entry unreadable conv=%s", conversation_id, exc_info=True)
        return None
