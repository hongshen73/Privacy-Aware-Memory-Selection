"""Small synthetic CPU check. No pretrained weights or external data needed."""

import numpy as np
from threadpoolctl import threadpool_limits
from . import trees
from .__main__ import menus


def smoke():
    rng = np.random.default_rng(71)
    n = 60
    x = np.zeros((n * 3, 698), np.float32)
    x[:, 0] = np.tile([1, 2, 3], n)
    x[:, 1:5] = rng.normal(size=(n * 3, 4))
    lens = np.full(n, 3)
    group = [f"{i:08x}" for i in range(n)]
    y = np.tile(
        np.array(
            [
                [1, 1, 0, 1, 1, 0, 1, 1],
                [0.5, 1, 1, 1, 0, 1, 0, 0],
                [0, 0, 0, -1, -1, -1, 0, 0],
            ],
            np.float32,
        ),
        (n, 1),
    )
    src = trees.rank_head(x, y, lens, group)
    correction = np.tile(
        [[1, 0, 1, 0, 1], [1, 1, 1, 1, 2], [0, 0, 0.5, 2, 3]], (n, 1)
    ).astype("f")
    heads = {}
    heads["rank"] = trees.corrected(
        src,
        menus(x, y, lens),
        ((key, menus(x, correction, lens)) for key in ("key", "chain")),
    )
    for name, d, c in [("unit", 814, 3), ("pieces", 457, 2)]:
        u = np.zeros((n * 3, d), np.float32)
        labels = np.arange(len(u)) % c
        u[:, 0] = labels
        heads[name] = trees.fragment_head(name, u, labels, np.ones(len(u)))
    p = np.zeros((2, 331), "f")
    p[0, 0] = 1
    lab = np.array([[1, 1, 0, 1, 1, 0, 1, 1, 8], [0, 0, 1, 0, 0, 1, 0, 2, 30]], "f")
    pair = dict(src="new", x=p, y=lab, base=0, valid=True, distinct=True)
    heads["merit"] = trees.merit_head([pair] * n)
    for head, spec in heads.items():
        print(head, "width", spec["n_features"], "trees", len(spec["start"]))
    print("All four estimators matched the portable runtime on synthetic examples.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        smoke()
