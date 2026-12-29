"""Portable exact inference for trained numeric histograms. No sklearn/pickle requirement for release."""

import numpy as np


class Boost:
    def __init__(self, spec):
        self.classes_ = np.asarray(spec["classes"], int)
        self.base = np.asarray(spec["base"], float)
        self.feature = np.asarray(spec["feature"], np.int32)
        self.threshold = np.asarray(spec["threshold"], float)
        self.value = np.asarray(spec["value"], float)
        self.left = np.asarray(spec["left"], np.int32)
        self.right = np.asarray(spec["right"], np.int32)
        self.start = np.asarray(spec["start"], np.int32)
        self.depth = spec["depth"]
        self.nc = spec["n_features"]

    def decision_function(self, x):
        assert x.ndim == 2 and x.shape[1] == self.nc and np.isfinite(x).all()
        if not len(x):
            return np.array([])
        outputs = []
        for j in range(0, len(x), 192):
            a = x[j : j + 192]
            ix = np.arange(len(a), dtype=np.int32)[:, None]
            q = self.start[None, :]
            for _ in range(self.depth):
                q = np.where(
                    a[ix, self.feature[q]] <= self.threshold[q], self.left[q], self.right[q]
                )
            vals = self.value[q].reshape(len(a), -1, len(self.base))
            ans = np.broadcast_to(self.base, (len(a), len(self.base))).copy()
            for k in range(vals.shape[1]):
                ans += vals[:, k, :]
            outputs.append(ans)
        raw = np.concatenate(outputs)
        return raw[:, 0] if raw.shape[1] == 1 else raw

    def predict_proba(self, x):
        s = self.decision_function(x)
        if len(self.classes_) == 2:
            p = 1.0 / (1.0 + np.exp(-s))
            return np.stack((1 - p, p), -1)
        e = np.exp(s - s.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(1)]
