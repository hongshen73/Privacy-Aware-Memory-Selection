"""Generic coarse labels on legally separable pieces. No string tests against prompt formats."""

import numpy as np
from .lexical import (
    editable,
    whole_unit,
    clips,
    events,
    words,
    normalized,
    symbols,
    subsample,
    layout,
)
from .tabular import intent


def units(c):
    free = editable(c)
    return [
        (i, j, l, r)
        for i in range(len(c["records"]))
        for j, (l, r) in enumerate(whole_unit(c, i) if free else clips(c, i))
    ]


def texts(c):
    return [c["records"][i][l:r] for i, j, l, r in units(c)]


def goal(c, target):
    known = dict(zip(*target, strict=True))
    out = []
    for i, j, l, r in units(c):
        d = known.get(i, [])
        if editable(c):
            out.append(0 if not d else 1 if d == whole_unit(c, i) else 2)
        else:
            out.append(int(any(u <= l and r <= v for u, v in d)))
    return np.asarray(out, np.int32)


def portions(c, z):
    selected = []
    logits = []
    cursor = 0
    if editable(c):
        return z.argmax(1), None
    for i in range(len(c["records"])):
        n = len(clips(c, i))
        v = z[cursor : cursor + n, 1] - 0.5
        cursor += n
        counts = int(sum(v > 0))
        selected.append(0 if not counts else 1 if counts == n else 2)
        logits.extend(v)
    assert cursor == len(z)
    return np.asarray(selected, np.int32), np.asarray(logits, np.float32)


def voc(t):
    return set(normalized(k) for k in words(t) if k[:1].isalnum())


def flag(names, features):
    return np.asarray([[float(term in row) for term in features] for row in names], np.float32)


def tab(c, x, vocab, keep):
    u = units(c)
    m = len(u)
    bodies = texts(c)
    query, contract, deny, system, menu = events(c)
    idx = [v[0] for v in u]
    docs = [symbols(t) for t in bodies]
    context = list(map(symbols, events(c)))
    # Exclude self-links. For each token class count all exact matches, one and two hops to the request.
    feats = []
    rel = []
    for j in range(5):
        bags = [t[j] for t in docs]
        keys = [t[j] for t in context]
        edges = np.array(
            [[len(a & b) if i != k else 0 for k, b in enumerate(bags)] for i, a in enumerate(bags)],
            np.float32,
        )
        w = np.array([[len(a & b) for b in keys] for a in bags], np.float32)
        norms = np.array([max(1, len(a)) for a in bags])[:, None]
        unit = np.asarray(edges > 0, "f")
        reach = (unit @ unit > 0).astype("f")
        rel.extend(
            [
                w,
                w / norms,
                unit @ w,
                (reach @ w)[:, :3],
                unit.sum(1, keepdims=True),
                (unit @ unit.sum(1, keepdims=True)),
                edges.max(1, keepdims=True),
                edges.sum(1, keepdims=True) / norms,
            ]
        )
    for (i, j, l, r), t in zip(u, bodies):
        positions = 1 if editable(c) else len(clips(c, i))
        ids = subsample([vocab.get(normalized(w), 1) for w in words(t)], 18)
        a = [
            float(j == 0),
            float(j == positions - 1),
            float(positions > 1),
            l / max(1, len(c["records"][i])),
            (r - l) / max(1, len(c["records"][i])),
            *layout(t),
            *ids,
            *([0] * (18 - len(ids))),
        ]
        feats.append(a)
    shared = intent(x)
    p = flag([voc(contract), voc(query)], keep["prompt"]).flatten()
    r = flag([voc(b) for b in bodies], keep["record"])
    z = np.concatenate([shared, p])
    return np.column_stack(
        [
            np.broadcast_to(z, (m, len(z))),
            r,
            x["r"][idx, :],
            x["rs"][idx, :3],
            np.asarray(feats),
            *rel,
        ]
    ).astype(np.float32)
