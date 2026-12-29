"""Production decision functions are independent of outcomes and trained solely on fit groups."""

import numpy as np

SIGNS = np.array([1.0, 1.0, -1.0, 1.0, -1.0, 1.0])


def probabilities(logits):
    z = np.asarray(logits, dtype=np.float64)
    return 1 / (1 + np.exp(-np.clip(z, -200, 200)))


def utility(p, directory, coefficients):
    m = np.array(coefficients, dtype=np.float64)
    if m.shape != (6,) or not np.isfinite(m).all() or np.min(m) <= 0:
        raise ValueError("invalid order")
    a = p * (m * SIGNS)
    d = np.asarray(directory, dtype=float)
    while d.ndim < a.ndim - 1:
        d = d[..., None]
    a[..., 1] *= d
    return a[..., 0] + a[..., 1] + a[..., 3] + a[..., 5] + a[..., 2] + a[..., 4]
