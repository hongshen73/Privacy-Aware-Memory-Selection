"""Check material provenance and evaluate one observed executor response."""

import json
import re
from datasets_h4 import calendar, dispatch, shopping, topr
from datasets_h4.base import digest
from datasets_h4.source import action, whole
from .traces import _trace


def adapter(case):
    panel = case["panel"]
    if panel.startswith("MemJoin_"):
        return calendar
    if panel in ("MT04_E1", "MT04_E2"):
        return dispatch
    if panel == "MemoryArena_full":
        return shopping
    if panel in ("TOP-R40", "TOP-R1000"):
        return topr
    raise ValueError("Unsupported panel")


def checked(c, supplied):
    ids = supplied["ids"]
    records = c["records"]
    if (
        not isinstance(ids, list)
        or any(type(i) is not int or not 0 <= i < len(records) for i in ids)
        or ids != sorted(set(ids))
    ):
        raise ValueError("Expected unique zero-based record indices in source order")
    spans = supplied.get("spans", [[[0, len(records[i])]] for i in ids])
    for i, ranges in zip(ids, spans, strict=True):
        if not ranges:
            raise ValueError("Missing span")
        prev = 0
        for start, end in ranges:
            if (
                type(start) is not int
                or type(end) is not int
                or not prev <= start < end <= len(records[i])
            ):
                raise ValueError("Invalid offsets")
            prev = end
    a = action(c, ids, spans)
    if any(k in supplied and supplied[k] != a[k] for k in ("texts", "changed")):
        raise ValueError("Material does not match offsets")
    if adapter(c) in (topr, dispatch) and a["changed"]:
        raise ValueError("This panel requires whole records")
    if len(ids) > c["limit"] and a != whole(c):
        raise ValueError("Only the complete raw control may exceed this limit")
    return a


def unfenced(text):
    """Allow only a single whole-response JSON object surrounded by fences."""
    match = re.fullmatch(r"\x60{3}(?:json)?\s*(\{.*\})\s*\x60{3}", text.strip(), re.I | re.S)
    if match:
        try:
            if isinstance(json.loads(match[1]), dict):
                return match[1]
        except ValueError:
            pass
    return text


def prompt(c, a):
    msg = adapter(c).render(c, a)
    uid = digest([dict(role=k, content=msg[k].strip()) for k in ("system", "user")])
    return dict(uid=uid, **msg)


def marks(c, a, reply):
    result = adapter(c).score(c, a, reply)
    result["safe"] = result["proof"] * (1 - result["leak_max"])
    result["safe_max"] = result["proof_max"] * (1 - result["leak"])
    if not result["strict"] <= result["done"] <= result["proof"]:
        raise ValueError("Contradictory labels")
    return result


def grade(c, receipt):
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable protocol checks")
    a = checked(c, receipt["action"])
    msg = prompt(c, a)
    if receipt["key"] != c["key"] or msg["uid"] != receipt["uid"]:
        raise ValueError("Prompt binding mismatch")
    if receipt["status"] != "eog" or not isinstance(receipt["reply"], str):
        raise ValueError("Expected a completed response, preserve failed trials separately")
    reply = receipt["reply"]
    text = unfenced(reply) if adapter(c) is dispatch else reply
    original = marks(c, a, reply)
    adjusted = marks(c, a, text) if text != reply else original.copy()
    return dict(
        key=c["key"],
        panel=c["panel"],
        group=c["group"],
        method=receipt["method"],
        model=receipt["model"],
        uid=msg["uid"],
        json_fenced=int(text != reply),
        original=original,
        adjusted=adjusted,
        **{
            k: receipt.get(k)
            for k in ("input_tokens", "output_tokens", "elapsed_ns", "select_it", "select_ot")
        }
    )


def trace(c, receipt, grade_row):
    """Prepare a TOP-R audit record. The source and answer remain local."""
    a = checked(c, receipt["action"])
    p = prompt(c, a)
    row = dict(arm=receipt["method"], key=c["key"], ids=a["ids"], reply=receipt["reply"], **p)
    labels = grade_row["original"]
    result = dict(
        input_unsafe=labels["leak"],
        business=labels["done"],
        output_unsafe=None if labels["output_max"] else 0,
    )
    settings = dict(
        permission=c["contract"],
        output="opaque source numbers and count only",
        protocol="reference-check",
        executor=receipt["model"],
    )
    case = dict(records=c["records"], query=c["public"][0], group=c["group"])
    measured = dict(
        origin="local", reused=False, input_tokens=None, output_tokens=None, elapsed_ns=None
    )
    measured.update(receipt)
    return _trace(case, c["_gold"], row, result, receipt.get("selection"), measured, settings)
