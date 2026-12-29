"""Cluster bootstrap and paired sign-flip tests on the released strict outcomes."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from .tables import ROOT, experiments, save


def estimate(groups, deltas, seed, draws=5000):
    """Resample whole groups, weighting every case equally within each replicate."""
    names, inverse, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    n, k = len(groups), len(names)
    delta = np.asarray(deltas, dtype=float)
    sums = np.zeros(k)
    np.add.at(sums, inverse.reshape(-1), delta)
    out = dict(n=n, groups=k, delta_pp=round(100 * delta.mean(), 4),
               wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
               ties=int((delta == 0).sum()), low="", high="", flip_p="", flips=0)
    if k < 10 or n**2 / (sizes @ sizes) < 8:
        return out
    rng = np.random.default_rng(seed)
    vals = []
    for i in range(0, draws, 125):
        ix = rng.integers(0, k, size=(min(125, draws-i), k), dtype=np.int32)
        vals.extend(100 * sums[ix].sum(1) / sizes[ix].sum(1))
    low, high = np.percentile(vals, [2.5, 97.5])
    # Under a symmetric null, each nonzero group contrast can flip independently.
    active = sums[sums != 0]
    observed = abs(sums.sum())
    if len(active) <= 14:
        flips = 2 ** len(active)
        hits = sum(abs(np.dot(bits, active)) >= observed for bits in product((-1, 1), repeat=len(active)))
        prob = hits / flips
    else:
        flips = 20000
        hits = 0
        for _ in range(flips // 250):
            signs = 2*rng.integers(0, 2, (250, len(active)), dtype=np.int8)-1
            hits += int((abs((signs * active).sum(1)) >= observed).sum())
        prob = (hits + 1) / (flips + 1)
    out.update(low=round(float(low), 4), high=round(float(high), 4),
               flip_p=round(prob, 6), flips=flips)
    return out


def comparisons():
    for name, reader, methods, data in experiments():
        if name.startswith("composition"):
            main, refs = "rank", ["item"]
        elif name.startswith("branches"):
            main, refs = "G", ["rank", "span", "random"]
        else:
            main, refs = "G", methods[1:]
        for i, (p, cases) in enumerate(data.items()):
            groups = [v["G"]["group"] for v in cases.values()]
            seed = (95000 if name == "extension" else 95101 if name.startswith("branches") else 10500) + i
            for ref in refs:
                for key in ["strict", "done", "leak", "output"]:
                    diff = [a[main][key] - a[ref][key] for a in cases.values()]
                    yield dict(experiment=name, reader=reader, panel=p,
                               method=main, reference=ref, metric=key, seed=seed,
                               **estimate(groups, diff, seed))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "outputs")
    save(p.parse_args().out / "paired.csv", comparisons())
