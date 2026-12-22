"""A request's stages partition its wall-clock time."""
from __future__ import annotations

import logging

from virtual_context.proxy import request_timeline


def test_stages_add_up_to_the_total_and_are_logged_in_order(monkeypatch, caplog):
    clock = [100.0]
    monkeypatch.setattr(request_timeline.time, "monotonic", lambda: clock[0])
    timeline = request_timeline.start()
    for stage, seconds in (("read_body", 0.25), ("prepare", 1.5), ("upstream", 2.0), ("prepare", 0.25)):
        clock[0] += seconds
        request_timeline.mark(stage)

    assert round(sum(timeline.stages.values()), 3) == round(timeline.total_ms(), 3) == 4000.0
    assert timeline.stages["prepare"] == 1750.0
    with caplog.at_level(logging.INFO, logger=request_timeline.logger.name):
        request_timeline.emit(conversation_id="c", turn=7)
        request_timeline.emit(conversation_id="c", turn=7)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("REQUEST_WALL")]
    assert len(lines) == 1
    assert lines[0].index("read_body=") < lines[0].index("prepare=") < lines[0].index("upstream=")
    assert "total=4000.0ms" in lines[0]


def test_a_fast_request_logs_nothing(monkeypatch, caplog):
    clock = [5.0]
    monkeypatch.setattr(request_timeline.time, "monotonic", lambda: clock[0])
    request_timeline.start()
    clock[0] += 0.2
    request_timeline.mark("prepare")
    with caplog.at_level(logging.INFO, logger=request_timeline.logger.name):
        request_timeline.emit(conversation_id="c")
    assert not caplog.records
