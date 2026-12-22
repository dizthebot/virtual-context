"""Where one proxied request spent its wall-clock time.

Each stage is the time since the previous mark, so the stages partition the
request: they never overlap and they add up to the total. Stages that only
exist inside another measurement (the preparation breakdown, the upstream
duration) leave gaps between them, and those gaps are where unexplained
latency hides.
"""
from __future__ import annotations

import contextvars
import logging
import time

logger = logging.getLogger(__name__)

_LOG_THRESHOLD_MS = 1_000.0

_current: contextvars.ContextVar["RequestTimeline | None"] = contextvars.ContextVar(
    "vc_request_timeline", default=None,
)


class RequestTimeline:
    def __init__(self) -> None:
        self._started = time.monotonic()
        self._last = self._started
        self.stages: dict[str, float] = {}
        self._emitted = False

    def mark(self, stage: str) -> None:
        now = time.monotonic()
        self.stages[stage] = self.stages.get(stage, 0.0) + (now - self._last) * 1000.0
        self._last = now

    def total_ms(self) -> float:
        return (self._last - self._started) * 1000.0

    def emit(self, *, conversation_id: str = "", turn: int = 0, payload_kb: float = 0.0) -> None:
        """Log the partition once, in stage order, when the request was slow enough to matter."""
        if self._emitted:
            return
        self._emitted = True
        total = self.total_ms()
        if total < _LOG_THRESHOLD_MS:
            return
        logger.info(
            "REQUEST_WALL conv=%s turn=%s payload=%sKB total=%.1fms %s",
            conversation_id or "none", turn, payload_kb, total,
            " ".join(f"{stage}={ms:.1f}ms" for stage, ms in self.stages.items()),
        )


def start() -> RequestTimeline:
    timeline = RequestTimeline()
    _current.set(timeline)
    return timeline


def mark(stage: str) -> None:
    timeline = _current.get()
    if timeline is not None:
        timeline.mark(stage)


def emit(**fields) -> None:
    timeline = _current.get()
    if timeline is not None:
        timeline.emit(**fields)
