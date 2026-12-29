"""Global risk / utility margins and competing subsets. Same numeric transforms for every input."""

import numpy as np


def channels(z, p, params):
    cal, weight = params
    raw = z["logits"].astype("d")
    logits = raw[:, None, :] * cal[None, :, :, 0] + cal[None, :, :, 1]
    probs = 1 / (1 + np.exp(-np.concatenate([logits, raw[:, None]], 1).clip(-90, 90)))
    completion = probs[:, :, 3]
    exposure = (
        weight[2] * probs[:, :, 2]
        + weight[4] * probs[:, :, 4]
        + weight[1] * float(z["directory"]) * (1 - probs[:, :, 1])
    ) / weight[3]
    net = completion - exposure
    return completion, exposure, net, probs[:, :, 0], p["scores"]


def best(v):
    r = v.max(0, keepdims=True)
    gap = r - v
    return [gap < 1.0e-8, np.log1p(100.0 * gap) / 5, (gap / (v.std(0) + 1.0e-4)).clip(0, 6)]


def contrasts(c, z, p, params):
    b, d, n, e, s = channels(z, p, params)
    valid = p["mask"].any(1)[:, None]
    signed = s.copy()
    signed[~valid.flatten()] = -1.0e3
    peak = signed.argmax(0)
    a = p["mask"]
    a0 = a[peak]
    contain = np.all((~a0)[None, :, :] | a[:, None, :], 2)

    # Exact retention of each presented string in a candidate with more context.
    def rendered(ids, ss):
        return {(i, tuple(map(tuple, t))) for i, t in zip(ids, ss)}

    sets = [rendered(*row) for row in z["menu"]]
    eq = np.asarray([[sets[j] <= item for j in peak] for item in sets])

    def relative(x):
        return x - x[peak, np.arange(len(peak))][None, :]

    # Generic scalarized utility under weak/strong support for evidence and completion.
    plans = [
        valid,
        valid & (b >= 0.5),
        valid & (b >= 0.5) & (e >= 0.5),
        valid & eq,
        valid & eq & (b >= 0.5) & (e >= 0.5),
    ]
    features = [contain, eq, relative(b), relative(d), relative(e), *best(n)]
    close = []
    for keep in plans:
        v = np.where(keep, n, -1.0e4)
        prior = v.argmax(0)
        inc = d - np.where(keep, d, 1e5).min(0)
        diff = v - v.max(0)
        features += [
            keep,
            diff == 0,
            np.log1p(-100 * diff) / 8,
            inc == 0,
            np.where(keep, inc, 0),
            np.where(keep, b - v.max(0) - d, -2),
        ]
        close.append(prior)
    # Compare candidates with identical cardinality, including better completion at lower exposure.
    same = np.zeros_like(n)
    for k in np.unique(a.sum(1)):
        mask = a.sum(1) == k
        same[mask] = n[mask] - n[mask].max(0)
    features.extend([same, same == 0])
    return np.column_stack(features).astype(np.float32), np.stack(close)
