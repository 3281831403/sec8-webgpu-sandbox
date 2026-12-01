"""Public smoke tests for the WebGPU dispatch sandbox."""

from __future__ import annotations

import pytest

from wgpusand import (
    align_bytes,
    groups_for,
    invocations,
    parse_dispatch,
    screen,
    submit,
    summary,
    threads,
)


def _limits(**over):
    base = {
        "max_groups": 65535,
        "max_invocations": 256,
        "max_bindings": 8,
        "max_bytes": 1024,
        "max_total": 1024,
        "max_dispatches": 6,
    }
    base.update(over)
    return base


def _plan():
    return {"bytes": 0, "dispatches": 0, "labels": ()}


def test_dispatch_folding_and_duplicates() -> None:
    record = parse_dispatch("  Main-Pass | groups=8,4,1 | wg=8,4,2 | bytes=13 | binds=3 | zz=1 ")
    assert record["label"] == "main-pass"
    assert record["groups"] == (8, 4, 1)
    assert record["wg"] == (8, 4, 2)
    assert record["bytes"] == 13
    assert record["binds"] == 3
    assert record["warnings"] == ["unknown:zz"]
    duplicate = parse_dispatch("main-pass|groups=8,4,1|groups=2,2,2|wg=8,4,2")
    assert duplicate["groups"] == (8, 4, 1)
    assert duplicate["warnings"] == ["duplicate:groups"]
    with pytest.raises(ValueError):
        parse_dispatch("main-pass|wg=8,4,2")


def test_group_count_and_alignment_round_up() -> None:
    assert groups_for(1000, 64) == 16
    assert groups_for(64, 64) == 1
    assert groups_for(0, 64) == 0
    assert align_bytes(13) == 16
    assert align_bytes(16) == 16
    assert align_bytes(17, 16) == 32
    assert align_bytes(0) == 0
    with pytest.raises(ValueError):
        align_bytes(4, 8)


def test_thread_counts() -> None:
    record = {"label": "main-pass", "groups": (2, 3, 1), "wg": (8, 4, 2), "bytes": 0, "binds": 0}
    assert invocations(record) == 64
    assert threads(record) == 384
    flat = {"label": "flat", "groups": (10, 1, 1), "wg": (64, 1, 1)}
    assert invocations(flat) == 64
    assert threads(flat) == 640


def test_screen_boundaries_and_bindings() -> None:
    limits = _limits(max_groups=1024)
    plan = _plan()
    at_edge = {"label": "edge", "groups": (1024, 1, 1), "wg": (1, 1, 1)}
    assert screen(plan, limits, at_edge)["codes"] == ()
    over = {"label": "over", "groups": (1025, 1, 1), "wg": (1, 1, 1)}
    assert screen(plan, limits, over)["codes"] == ("group-limit",)
    bound = {"label": "bound", "groups": (1, 1, 1), "wg": (1, 1, 1), "binds": 9}
    assert screen(plan, limits, bound)["codes"] == ("binding-limit",)
    roomy = {"label": "roomy", "groups": (1, 1, 1), "wg": (1, 1, 1), "binds": 8}
    assert screen(plan, limits, roomy)["codes"] == ()


def test_submit_is_capped_and_atomic() -> None:
    plan = _plan()
    limits = _limits()
    batch = ["p%d|groups=1,1,1|wg=4,4,4|bytes=10" % index for index in range(1, 8)]
    with pytest.raises(ValueError):
        submit(plan, batch[:2] + ["bad"], limits)
    assert plan == _plan()
    result = submit(plan, batch, limits)
    assert result["accepted"] == ("p1", "p2", "p3", "p4", "p5", "p6")
    assert result["reports"][6]["codes"] == ("too-many-dispatches",)
    assert result["plan"]["bytes"] == 72
    assert result["codes"] == []
    assert plan == _plan()
    assert summary(result["plan"]) == {
        "dispatches": 6,
        "bytes": 72,
        "labels": ("p1", "p2", "p3", "p4", "p5", "p6"),
    }