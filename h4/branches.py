"""Rank and Span actions, followed by the learned two-way choice."""

import numpy as np
from .source import action, identity
from .lexical import compose, text_features
from .units import goal, portions, tab
from .tabular import pieces
from .pool import cross_features, menu_features
from .advantages import contrasts
from .coverage95 import augment


def confidence(x):
    assert len(x)
    x = np.asarray(x, np.float64)
    return [
        x.min(),
        x.max(),
        x.mean(),
        x.std(),
        np.log(x.clip(1.0e-7, 1.0)).sum(),
        (x < 0.5).sum(),
        (x < 0.8).sum(),
    ]


def options(c, p, z, rank, u, clip):
    # Compute both actions independently. Only the retained two-branch features
    # are constructed. The graph tail was excluded from the merit tree at fit time.
    state, weight = portions(c, u)
    cand = [
        action(c, *z["menu"][int(np.argmax(rank))]),
        compose(c, state, clip if weight is None else weight),
    ]
    mid = [[a["ids"], a["spans"]] for a in cand]
    if any(ids for ids, _ in mid):
        m, delta, feat = cross_features(c, mid)
    else:
        # Both branches independently predicted withholding. No selected vertex exists to encode.
        m = np.zeros((len(mid), len(c["records"])), np.float32)
        delta = np.zeros_like(m)
        feat = np.zeros((len(mid), int(p["ns"])), np.float32)
    bst = np.sort(rank)
    tops = p["scores"].argmax(0)
    vals = [
        bst[-1],
        bst[-1] - bst[-2],
        bst.mean(),
        bst.std(),
        (bst > 0).sum(),
        len(bst),
        len(u),
        len(clip),
    ]
    for a in (u,):
        s = np.sort(a, axis=1)
        vals += [*confidence(s[:, -1]), *confidence(s[:, -1] - s[:, -2]), *confidence(a[:, 0])]
    q = np.concatenate([vals, p["y"].astype(float)])
    bank = []
    for k, act in enumerate(cand):
        y = [act["ids"], act["spans"]]
        truth = goal(c, y)
        ux = u[np.arange(len(truth)), truth]
        other = ux[truth > 0]
        tags = np.array(
            [int(ids == act["ids"] and sp == act["spans"]) for ids, sp in z["menu"]], bool
        )
        iid = (m[k] == p["mask"]).all(1)
        near = []
        for take in (tags, iid):
            near.extend(
                [int(take.any()), int(take.sum()), rank[take].max() if take.any() else -50.0]
            )
            near.extend(take[tops].astype(float))
        pairs = []
        for j, alt in enumerate(cand):
            match = m[k] == m[j]
            left = dict(zip(act["ids"], act["texts"]))
            right = dict(zip(alt["ids"], alt["texts"]))
            both = sum(left.get(i) == right.get(i) for i in range(len(m[k])))
            pairs.extend(
                [
                    k == j,
                    match.mean(),
                    match.all(),
                    both / len(m[k]),
                    float(identity(act) == identity(alt)),
                    len(left) - len(right),
                ]
            )
        row = np.concatenate(
            [
                q,
                feat[k, :-45],
                near,
                pairs,
                confidence(ux),
                confidence(other if len(other) else [0]),
                [
                    (u.argmax(1) == truth).mean(),
                    (delta[k] > 0).sum(),
                    len(act["ids"]),
                    sum(len(t) for t in act["texts"]),
                ],
            ]
        )
        bank.append(row)
    a = np.asarray(bank, np.float32)
    assert np.isfinite(a).all()
    return cand, a


def evaluate(net, c, z):
    p = menu_features(c, z, net.params)
    compare = contrasts(c, z, p, net.params)[0].astype("e")
    f = text_features(c, net.vocab)
    feat = np.column_stack(
        (p["x"], np.broadcast_to(p["y"], (len(p["x"]), len(p["y"]))), compare)
    ).astype("f")
    ranks = net.tree["rank"].decision_function(augment(c, z, feat))
    x = tab(c, f, net.vocab, net.terms)
    u = np.zeros((len(x), 3), np.float32)
    u[:, net.tree["unit"].classes_] = net.tree["unit"].predict_proba(x)
    loc, x = pieces(f, f["lengths"] >= 2)
    clip = np.zeros(len(f["u"]))
    if len(loc):
        clip[loc] = net.tree["pieces"].decision_function(x)
    pair, q = options(c, p, z, ranks, u, clip)
    if not all(np.isfinite(x).all() for x in (feat, u, clip, ranks, q)):
        raise ValueError("Nonfinite branch feature")
    scores = net.tree["merit"].decision_function(q)
    return pair, float(scores[1] - scores[0])
