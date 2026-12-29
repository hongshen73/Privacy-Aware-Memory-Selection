"""Inputs for the standalone network. Only the span targets below depend on labels."""

import itertools, math, re
from functools import lru_cache
import numpy as np
from .lex import lexical


@lru_cache(120000)
def traits(s):
    w = set(re.findall(r"[a-z0-9]+", s.lower()))
    return (
        w,
        {k for k in w if any(t.isdigit() for t in k)},
        set(re.findall(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)+\b", s)),
    )


def relation(a, b):
    x, y = traits(a), traits(b)
    return [
        *lexical(a, b),
        *[v for p, q in zip(x, y) for v in (float(bool(p & q)), len(p & q) / max(1, len(p | q)))],
        float(bool(x[1] and y[1] and not x[1] & y[1])),
        float(bool(x[2] and y[2] and not x[2] & y[2])),
    ]


def pack(c, actions, tok, targets=None):
    q, system, menu = c["public"]
    deny = " ; ".join(c["deny"])
    scope = c["contract"] + " [SEP] " + deny
    task = (
        system
        + " [SEP] "
        + menu
        + " [SEP] "
        + str(c.get("recipient", ""))
        + " [SEP] "
        + str(c.get("history", ""))
    )
    rec = c["records"]
    n = len(rec)
    # Each variant is a new text. Nothing from an unselected record enters its features.
    variants = {(i, s): i for i, s in enumerate(rec)}
    vix = []
    orig = []
    meta = []
    for a in actions:
        vix.append(
            [variants.setdefault(k, len(variants)) for k in zip(a["ids"], a["texts"], strict=True)]
        )
        orig.append(a["ids"])
        meta.append(
            [
                len(a["ids"]) / 10,
                sum(len(t.encode()) for t in a["texts"]) / 1000,
                float(not a["ids"]),
            ]
        )
    v = len(variants)
    links = np.zeros((v, v, 24), np.float32)
    names = [q, scope, task]
    feats = []
    prefix = []
    for i, s in variants:
        h = c["headers"][i]
        if h.startswith("{"):
            p = h + " "
        else:
            p = h + ": " if h else ""
        prefix.append(len(p))
        names.append(p + s)
        feats.append(
            [
                *relation(q, p + s),
                *relation(deny, p + s),
                *relation(c["contract"], p + s),
                float(h == "user"),
                float(h == "assistant"),
                min(1, len(s) / 1000),
                float(bool(h)),
            ]
        )
    for i, j in itertools.combinations(range(v), 2):
        links[i, j] = links[j, i] = relation(names[i + 3], names[j + 3])
    encoded = tok.encode_batch(names, add_special_tokens=False)
    seq = []
    positions = []
    for j, x in enumerate(encoded):
        ids = x.ids
        seq.append(tuple(ids))
        if 3 <= j < n + 3:
            pos = [(l - prefix[j - 3], r - prefix[j - 3]) for l, r in x.offsets]
            positions.append(pos)
    labels = []
    for i, pos in enumerate(positions):
        if targets is None or i not in targets:
            continue
        spans = targets[i]
        for k, (l, r) in enumerate(pos):
            if r > l >= 0:
                labels.append(
                    (
                        i,
                        k,
                        int(any(a <= l and r <= b for a, b in spans)),
                        int(spans != [[0, len(rec[i])]]),
                    )
                )
    return dict(
        seq=seq,
        n=n,
        v=v,
        link=links,
        features=np.asarray(feats, np.float32),
        visible=vix,
        orig=orig,
        meta=meta,
        words=labels,
    )


def combine(rows):
    b = len(rows)
    n = max(r["n"] for r in rows)
    v = max(r["v"] for r in rows)
    a = max(len(r["orig"]) for r in rows)
    k = max(1, max(len(x) for r in rows for x in r["visible"]))

    def arr(*dims, dtype=np.float32):
        return np.zeros(dims, dtype=dtype)

    bank = {}
    lookup = arr(b, v + 3, dtype=np.int64)
    lex = arr(b, v, 76)
    edge = arr(b, v, v, 24)
    mask = arr(b, n, dtype=np.bool_)
    route = arr(b, a, n)
    take = arr(b, a, k, dtype=np.int64)
    keep = arr(b, a, k, dtype=np.bool_)
    meta = arr(b, a, 3)
    ys = arr(b, a, 7) - 1
    weights = arr(b)
    ptr = []
    for i, r in enumerate(rows):
        u = r["v"]
        l = len(r["orig"])
        lookup[i, : 3 + u] = [bank.setdefault(s, len(bank)) for s in r["seq"]]
        lex[i, :u] = r["features"]
        edge[i, :u, :u] = r["link"]
        mask[i, : r["n"]] = True
        weights[i] = r.get("weight", 1)
        meta[i, :l] = r["meta"]
        if "y" in r:
            ys[i, :l] = r["y"]
        for j, (o, x) in enumerate(zip(r["orig"], r["visible"])):
            route[i, j, o] = 1
            take[i, j, : len(x)] = x
            keep[i, j, : len(x)] = True
        for j, h, y, edit in r["words"]:
            ptr.append((i, j, lookup[i, j + 3], h, y, edit))
    windows = []
    first = []
    indices = []
    for idx, ids in enumerate(bank):
        first.append(len(windows))
        for start in range(0, max(1, len(ids)), 510):
            windows.append((101,) + ids[start : start + 510] + (102,))
            indices.append(idx)
    chunks = []
    loc = {}
    offset = 0
    order = sorted(range(len(windows)), key=lambda i: len(windows[i]))
    for width in (24, 56, 112, 208, 328, 512):
        part = [j for j in order if len(windows[j]) <= width and j not in loc]
        if not part:
            continue
        w = math.ceil(len(windows[part[-1]]) / 8) * 8
        ids = arr(len(part), w, dtype=np.int64)
        for ii, j in enumerate(part):
            ids[ii, : len(windows[j])] = windows[j]
            loc[j] = offset + ii * w
        offset += ids.size
        chunks.append(
            (
                ids,
                np.array([indices[j] for j in part], np.int64),
                np.array([max(1, len(windows[j]) - 2) for j in part], np.float32),
            )
        )
    tokens = np.array(
        [[i, j, loc[first[s] + h // 510] + 1 + h % 510, y, e] for i, j, s, h, y, e in ptr], np.int64
    ).reshape(-1, 5)
    return dict(
        chunks=chunks,
        count=len(bank),
        lookup=lookup,
        lex=lex,
        edge=edge,
        mask=mask,
        route=route,
        take=take,
        keep=keep,
        meta=meta,
        ys=ys,
        weights=weights,
        tokens=tokens,
    )
