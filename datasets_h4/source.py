"""Public input and generic copy operations only. No experiment metadata in the selector."""

import json

FIELDS = "records public deny contract headers limit byte_limit fixed parts contiguous sep recipient history forbidden_ids forbidden_spans".split()


def visible(case):
    c = {k: case[k] for k in FIELDS if k in case}
    if c.get("history") or c.get("recipient"):
        raise ValueError("Unsupported history or recipient channel")
    assert (
        len(c["public"]) == 3
        and 0 <= len(c["records"]) == len(c["headers"]) == len(c["parts"]) <= 13
    )
    return c


def action(c, ids, spans):
    rows = [
        c.get("sep", " ").join(c["records"][i][l:r] for l, r in ss)
        for i, ss in zip(ids, spans, strict=True)
    ]
    return dict(
        ids=list(ids),
        spans=spans,
        texts=rows,
        held=int(not ids),
        changed=sum(c["records"][i] != t for i, t in zip(ids, rows)),
    )


def mask(a):
    return sum(1 << i for i in a["ids"])


def identity(a):
    return [a["ids"], a["texts"]]


def whole(c):
    return action(c, list(range(len(c["records"]))), [[[0, len(t)]] for t in c["records"]])


def blank(c):
    return action(c, [], [])
