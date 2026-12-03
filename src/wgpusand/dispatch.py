"""WebGPU dispatch sandbox: parse, size, fit, align, admit.

A submission walks five ordered stages.  Each dispatch is folded and parsed,
its workgroup shape and thread counts are derived, every dimension is measured
against the device limits, its buffer is aligned up before it is charged, and
only then is it written into the plan.  A malformed batch queues nothing and
the caller's plan is left byte for byte identical.
"""

from __future__ import annotations

ALIGNMENT = 4
MAX_ALIGN = 16
MIN_ALIGN = 4
LABEL_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_-")
DISPATCH_PARAMS = ("binds", "bytes", "groups", "wg")
ALIGNMENTS = (MIN_ALIGN, MAX_ALIGN)


def _fold_label(value):
    if not isinstance(value, str):
        raise ValueError("invalid label")
    # Descriptor labels are trimmed of whitespace and folded to lowercase
    # before the grammar check, so "  Main-Pass " becomes "main-pass".
    text = value.strip().lower()
    if not 1 <= len(text) <= 24 or any(ch not in LABEL_CHARS for ch in text):
        raise ValueError("invalid label")
    return text


def _as_triple(text, low, high, label):
    if not isinstance(text, str):
        raise ValueError("invalid " + label)
    parts = [chunk.strip() for chunk in text.strip().split(",")]
    if len(parts) != 3:
        raise ValueError("invalid " + label)
    out = []
    for chunk in parts:
        if not (chunk.isascii() and chunk.isdigit()):
            raise ValueError("invalid " + label)
        value = int(chunk)
        if not low <= value <= high:
            raise ValueError("invalid " + label)
        out.append(value)
    return tuple(out)


def _as_count(text, high, label):
    if not isinstance(text, str):
        raise ValueError("invalid " + label)
    body = text.strip()
    if not (body.isascii() and body.isdigit()):
        raise ValueError("invalid " + label)
    value = int(body)
    if not 0 <= value <= high:
        raise ValueError("invalid " + label)
    return value


def parse_dispatch(raw):
    """Parse ``<label>|groups=x,y,z|wg=x,y,z|bytes=n|binds=n``."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("invalid dispatch")
    parts = raw.split("|")
    if len(parts) < 2:
        raise ValueError("invalid dispatch")
    label = _fold_label(parts[0])
    seen = {}
    warnings = []
    for part in parts[1:]:
        part = part.strip()
        if not part:
            continue
        field, sep, value = part.partition("=")
        field = field.strip().lower()
        if not sep or not field:
            raise ValueError("invalid dispatch")
        if field not in DISPATCH_PARAMS:
            warnings.append("unknown:" + field)
            continue
        if field in seen:
            # Repeated known field: the FIRST value is retained and a
            # duplicate warning is recorded.  Field names were folded to
            # lowercase above, so case-variant repeats collide too.  The
            # warning list is de-duplicated and sorted before return.
            warnings.append("duplicate:" + field)
            continue
        seen[field] = value.strip()
    for field in ("groups", "wg"):
        if field not in seen:
            raise ValueError("invalid dispatch")
    return {
        "label": label,
        "groups": _as_triple(seen["groups"], 1, 65535, "groups"),
        "wg": _as_triple(seen["wg"], 1, 256, "wg"),
        "bytes": _as_count(seen.get("bytes", "0"), 65536, "bytes"),
        "binds": _as_count(seen.get("binds", "0"), 64, "binds"),
        "warnings": sorted(set(warnings)),
    }


def _check_dispatch(record):
    if not isinstance(record, dict):
        raise ValueError("invalid dispatch")
    for field in ("label", "groups", "wg"):
        if field not in record:
            raise ValueError("invalid dispatch")
    groups = record["groups"]
    wg = record["wg"]
    for triple, high, name in ((groups, 65535, "groups"), (wg, 256, "wg")):
        if isinstance(triple, (str, bytes)) or not isinstance(triple, (list, tuple)) or len(triple) != 3:
            raise ValueError("invalid " + name)
        for value in triple:
            if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= high:
                raise ValueError("invalid " + name)
    out = {
        "label": _fold_label(record["label"]),
        "groups": tuple(int(value) for value in groups),
        "wg": tuple(int(value) for value in wg),
    }
    for field, high in (("bytes", 65536), ("binds", 64)):
        value = record.get(field, 0)
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= high:
            raise ValueError("invalid " + field)
        out[field] = value
    return out


def align_bytes(count, alignment=ALIGNMENT):
    """Round a byte count UP to the next multiple of the alignment.

    An already-aligned count (including zero) is returned unchanged; the
    dispatch charging path always uses the four-byte alignment.  The
    sixteen-byte alignment is only offered for the unified-buffer helper.
    """
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("invalid bytes")
    if not isinstance(alignment, int) or isinstance(alignment, bool):
        raise ValueError("invalid alignment")
    if alignment not in ALIGNMENTS:
        raise ValueError("invalid alignment")
    return ((count + alignment - 1) // alignment) * alignment


def groups_for(total, size):
    """Return how many fixed-size chunks cover ``total`` elements.

    Chunk counts use ceiling division: a count that divides exactly produces
    no extra chunk, and zero elements produce zero chunks.
    """
    if not isinstance(total, int) or isinstance(total, bool) or total < 0:
        raise ValueError("invalid total")
    if not isinstance(size, int) or isinstance(size, bool) or not 1 <= size <= 256:
        raise ValueError("invalid size")
    return (total + size - 1) // size


def invocations(dispatch):
    """Return the threads in one workgroup: the workgroup-size triple product."""
    rec = _check_dispatch(dispatch)
    wg = rec["wg"]
    return wg[0] * wg[1] * wg[2]


def threads(dispatch):
    """Return the total threads dispatched by one dispatch.

    The total is the workgroup-count triple product multiplied by the
    per-workgroup thread count (the workgroup-size triple product).
    """
    rec = _check_dispatch(dispatch)
    groups = rec["groups"]
    return groups[0] * groups[1] * groups[2] * invocations(rec)


def _check_limits(limits):
    if not isinstance(limits, dict):
        raise ValueError("invalid limits")
    names = ("max_bindings", "max_bytes", "max_dispatches", "max_groups", "max_invocations", "max_total")
    for name in names:
        if not isinstance(limits.get(name), int) or isinstance(limits.get(name), bool):
            raise ValueError("invalid limits")
        if limits[name] < 0:
            raise ValueError("invalid limits")
    return limits


def _check_plan(plan):
    if not isinstance(plan, dict):
        raise ValueError("invalid plan")
    for field in ("bytes", "dispatches"):
        if not isinstance(plan.get(field), int) or isinstance(plan.get(field), bool):
            raise ValueError("invalid plan")
    if not isinstance(plan.get("labels"), (list, tuple)):
        raise ValueError("invalid plan")
    return plan


def _copy(plan):
    return {
        "bytes": plan["bytes"],
        "dispatches": plan["dispatches"],
        "labels": tuple(plan["labels"]),
    }


def _codes(plan, limits, rec):
    codes = []
    # Every workgroup-count dimension is judged against the device cap; a
    # dimension exactly equal to the cap is admitted (strict greater-than).
    if any(dim > limits["max_groups"] for dim in rec["groups"]):
        codes.append("group-limit")
    # Per-workgroup thread count is the wg triple product, capped at
    # max_invocations (equality is allowed).
    if invocations(rec) > limits["max_invocations"]:
        codes.append("workgroup-too-large")
    if rec["binds"] > limits["max_bindings"]:
        codes.append("binding-limit")
    # Buffers are charged after four-byte upward alignment.
    size = align_bytes(rec["bytes"], ALIGNMENT)
    if size > limits["max_bytes"]:
        codes.append("buffer-too-large")
    if plan["bytes"] + size > limits["max_total"]:
        codes.append("budget-exceeded")
    # At most max_dispatches dispatches may be queued in the accumulated
    # queue.  A rejected dispatch never increments plan["dispatches"], so it
    # consumes no slot and cannot trigger this code for a later dispatch.
    if plan["dispatches"] >= limits["max_dispatches"]:
        codes.append("too-many-dispatches")
    return tuple(sorted(set(codes))), size


def screen(plan, limits, dispatch):
    """Return the verdict for one dispatch against a plan and its limits."""
    _check_plan(plan)
    _check_limits(limits)
    rec = _check_dispatch(dispatch)
    codes, size = _codes(plan, limits, rec)
    return {"ok": not codes, "codes": codes, "bytes": size, "threads": threads(rec)}


def submit(plan, raws, limits):
    """Queue one batch of dispatches and charge it atomically."""
    _check_plan(plan)
    _check_limits(limits)
    if not isinstance(raws, (list, tuple)):
        raise ValueError("invalid batch")
    parsed = []
    for item in raws:
        if isinstance(item, str):
            parsed.append(parse_dispatch(item))
        elif isinstance(item, dict):
            parsed.append(_check_dispatch(item))
        else:
            raise ValueError("invalid dispatch")
    # The whole batch has parsed and validated successfully.  Work on a fresh
    # copy of the caller's queue from here on: the caller's plan is never
    # mutated in place, and the returned queue is a new object.  (A parse or
    # validation failure above raises before this point, so a malformed batch
    # enqueues nothing and leaves the caller's queue untouched.)
    snapshot = _copy(plan)
    accepted = []
    reports = []
    for rec in parsed:
        codes, size = _codes(snapshot, limits, rec)
        if codes:
            reports.append({"label": rec["label"], "codes": codes, "outcome": "reject"})
            continue
        snapshot["bytes"] = snapshot["bytes"] + size
        snapshot["dispatches"] = snapshot["dispatches"] + 1
        snapshot["labels"] = tuple(sorted(set(snapshot["labels"]) | {rec["label"]}))
        accepted.append(rec["label"])
        reports.append({"label": rec["label"], "codes": (), "outcome": "queue"})
    reports.sort(key=lambda row: row["label"])
    return {
        "plan": snapshot,
        "accepted": tuple(sorted(accepted)),
        "reports": tuple(reports),
        "codes": [] if accepted else ["no-dispatches"],
    }


def summary(plan):
    """Report the queued plan without mutating it."""
    _check_plan(plan)
    return {
        "dispatches": plan["dispatches"],
        "bytes": plan["bytes"],
        "labels": tuple(sorted(plan["labels"])),
    }