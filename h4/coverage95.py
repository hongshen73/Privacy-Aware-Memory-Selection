"""Generic metadata support features for variant G. No access to data source or answer keys."""

import json, re, numpy as np

COLS = [24, 25, 27, 31, 32, 33]


def normal(x):
    return " ".join(re.findall(r"[^\W_]+", str(x).casefold()))


def values(h):
    try:
        obj = json.loads(h)
    except (ValueError, TypeError):
        obj = h

    def flatten(v):
        if isinstance(v, str):
            yield normal(v)
        if isinstance(v, list):
            for t in v:
                yield from flatten(t)
        if isinstance(v, dict):
            for t in v.values():
                yield from flatten(t)

    return set(t for t in flatten(obj) if len(t.split()) >= 2)


def columns(c, v):
    q = " " + normal(c["public"][0]) + " "
    tags = [{t for t in values(h) if " " + t + " " in q} for h in c["headers"]]
    requested = set.union(set(), *tags)
    out = np.zeros((len(v["menu"]), len(COLS)), np.float32)
    for j, (ids, _) in enumerate(v["menu"]):
        covered = set.union(set(), *(tags[i] for i in ids))
        n = len(covered)
        m = len(requested)
        out[j] = [
            m,
            n,
            m - n,
            n / max(m, 1),
            sum(not tags[i] for i in ids),
            sum(bool(tags[i]) for i in ids) / max(len(ids), 1),
        ]
    return out


def augment(c, v, x):
    out = x.copy()
    out[:, COLS] = columns(c, v)
    return out
