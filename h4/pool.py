"""Generic proposal features. No explicit policies or task recognition.
The same reference overlap, text and score summaries are computed on every action.
"""

from .base import WEIGHT, digest, fingerprint
import numpy as np
from .source import action
from .lexical import events, symbols, numbers, layout, editable


def cross_features(c, menu):
    n = len(c["records"])
    acts = [action(c, *r) for r in menu]
    ids = {}
    take = []
    ed = []
    use = np.zeros((len(menu), n), np.float32)
    change = np.zeros_like(use)
    for j, a in enumerate(acts):
        take.append([ids.setdefault((i, s), len(ids)) for i, s in zip(a["ids"], a["texts"])])
        use[j, a["ids"]] = 1
        change[j, a["ids"]] = [s != c["records"][i] for i, s in zip(a["ids"], a["texts"])]
        ed.append(a["changed"])
    variants = list(ids)
    nparts = len(variants)
    if nparts == 0:
        raise ValueError("only forced empty action")
    matrix = np.zeros((len(acts), nparts), np.float32)
    for i, ix in enumerate(take):
        matrix[i, ix] = 1
    den = use.sum(1)
    k = np.maximum(den, 1)
    query, contract, deny, sys, menu2 = map(symbols, events(c))
    ns = numbers(c["public"][0])
    qs = [query, contract, deny, sys, menu2]
    feat = []
    bags = []
    size = []
    for i, s in variants:
        h = c["headers"][i]
        t = symbols(s)
        bags.append(t)
        size.append(len(s.encode()))
        local = [
            float(bool(h)),
            len(s) / max(1, len(c["records"][i])),
            int(s != c["records"][i]),
            *layout(s),
        ]
        for b in qs:
            for x, y in zip(t, b):
                nz = len(x & y)
                local.extend([nz / max(1, len(x)), nz / max(1, len(y))])
        feat.append(local)
    length = matrix @ np.array(size, np.float32)
    tags = np.asarray(feat, "f")
    counts = den.astype(int)
    q = np.array(ns, "f").reshape(2, 14)
    sizeflags = (
        np.stack([q[:, counts], q[:, np.minimum(13, counts + 1)], q[:, np.maximum(0, counts - 1)]])
        .transpose(2, 0, 1)
        .reshape(len(acts), 6)
    )
    info = [
        den[:, None] / n,
        (den == 0)[:, None],
        (den == 1)[:, None],
        (den == n)[:, None],
        np.asarray(ed).reshape(-1, 1) / k[:, None],
        (length / np.maximum(1, sum(len(s.encode()) for s in c["records"])))[:, None],
        sizeflags,
        (matrix @ tags) / k[:, None],
        np.log1p(length[:, None]) / 8,
        (length / k)[:, None] / 400,
        (den[:, None] == np.arange(2, 7)[None]),
    ]
    # Multiple graphs are evaluated identically, including free text, numbers and exact alphanumeric identifiers.
    for idx in [2, 1, 3, 4, 0]:
        values = [b[idx] for b in bags]
        a = np.asarray(
            [
                [
                    len(v & w) if variants[i][0] != variants[j][0] else 0
                    for j, w in enumerate(values)
                ]
                for i, v in enumerate(values)
            ],
            np.float32,
        )
        edges = (a > 0).astype(np.float32)
        degree = (matrix @ edges) * matrix
        pairs = degree.sum(1) / 2
        active = (degree > 0).sum(1)
        # Expand from a single selected vertex. Stop at the fixed point within the induced subgraph.
        seen = np.zeros_like(matrix)
        seen[np.arange(len(acts)), matrix.argmax(1)] = den > 0
        for hop in range(1, n):
            nxt = np.maximum(seen, (seen @ edges > 0) * matrix)
            if np.array_equal(nxt, seen):
                break
            seen = nxt
        connected = ((seen.sum(1) == den) & (den >= 2)).astype(np.float32)
        has = connected.max() > 0
        countok = sizeflags[:, 0]
        linkmatch = connected * countok
        match = np.maximum(linkmatch.sum(), 0) > 0
        z = [
            pairs / k,
            (pairs >= 1),
            active / k,
            degree.max(1) / k,
            connected,
            np.log1p(((matrix @ a) * matrix).sum(1)) / 5,
            linkmatch,
            np.full(len(acts), has),
            np.full(len(acts), match),
        ]
        info.append(np.stack(z, -1))
    r = np.column_stack(info).astype(np.float32)
    assert np.isfinite(r).all()
    return use, change, r


def calibrations(folder, expected=WEIGHT):
    from safetensors import safe_open

    fingerprint(folder / "u6.safetensors", expected)
    with safe_open(str(folder / "u6.safetensors"), framework="np") as pack:
        cal = pack.get_tensor("calibration").astype(np.float64)
        theta = pack.get_tensor("net.order.theta").astype(np.float64)
    return cal, np.logaddexp(0, theta) + 0.04


def rank(z):
    order = (-z).argsort(0, kind="stable").argsort(0, kind="stable")
    return [order == 0, order < 3, 1.0 / (1.0 + order), z - z.max(0)]


def bank(z, params):
    cal, w = params
    logits = z["logits"].astype(np.float64)
    base = z["score"][:, None]
    # All six existing calibration parameter sets are applied to every neural output.
    p = 1 / (
        1 + np.exp(-np.clip(logits[:, None, :] * cal[None, :, :, 0] + cal[None, :, :, 1], -90, 90))
    )
    prob = 1 / (1 + np.exp(-np.clip(logits, -90, 90)))
    p = np.concatenate((p, prob[:, None, :]), axis=1)
    weight = w * np.array([1, float(z["directory"]), -1, 1, -1, 1])
    score = (p * weight).sum(-1)
    assert np.max(abs(score[:, -1, None] - base)) < 2e-5
    feats = [prob, logits / 10, score / 10, *rank(score)]
    alt = np.column_stack(
        (prob[:, 0], prob[:, 1], 1 - prob[:, 2], prob[:, 3], 1 - prob[:, 4], prob[:, 5])
    )
    feats.extend(rank(alt))
    for j in (0, 2, 3, 5):
        feats.extend([p[:, :, j], p[:, :, j] >= 0.5])
    return np.column_stack(feats).astype(np.float32), score.astype(np.float32)


def descriptor(c):
    q = events(c)
    return np.asarray(
        [
            len(c["records"]) / 12,
            c["limit"] / 12,
            float(editable(c)),
            float(bool(c.get("contiguous"))),
            float(bool(c.get("fixed"))),
            float(bool(c.get("byte_limit"))),
            float(any(c["headers"])),
            float(any(len(p) > 1 for p in c["parts"])),
            *[v for t in q for v in layout(t)],
            *numbers(q[0]),
        ],
        np.float32,
    )


def menu_features(c, z, params):
    assert z["sig"] == digest(c)
    mask, ed, struct = cross_features(c, z["menu"])
    neural, score = bank(z, params)
    return dict(
        x=np.column_stack([struct, neural]).astype(np.float16),
        mask=mask.astype(np.bool_),
        ed=ed.astype(np.bool_),
        y=descriptor(c).astype(np.float16),
        scores=score,
        ns=struct.shape[-1],
        ctx=z["ctx"],
    )
