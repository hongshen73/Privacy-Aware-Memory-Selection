"""Same visible action encoding as the original, plus the public service directory."""

import numpy as np, math


def combine(rows, targets=False):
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
    # Encode the service names in the same BERT text bank after all original sequences.
    ns = max(1, max(len(x["svc"]) for x in rows))
    se = arr(b, ns, dtype=np.int64)
    sm = arr(b, ns, dtype=np.bool_)
    status = arr(b, ns) - 2
    match = arr(b, v, ns, 3)
    member = arr(b, a, k) - 1 if targets else None
    present = arr(b, a, k) - 1 if targets else None
    goals = arr(b, a, k, ns) if targets else None
    for i, r in enumerate(rows):
        m = len(r["svc"])
        if not m:
            continue
        se[i, :m] = [bank.setdefault(tuple(seq), len(bank)) for seq in r["svc"]]
        sm[i, :m] = True
        status[i, :m] = r["policy"]
        match[i, : r["v"], :m, :] = r["match"]
        if not targets or not r["bindings"]:
            continue
        for j, (ids, y) in enumerate(zip(r["orig"], r["y"])):
            if y[6] != 0:
                continue
            member[i, j, : len(ids)] = 0
            present[i, j, : len(ids)] = 0
            for path, terminal, cls in r["bindings"]:
                if all(vv in ids for vv in path):
                    for vv in path:
                        member[i, j, ids.index(vv)] = 1
                    h = ids.index(terminal)
                    present[i, j, h] = 1
                    goals[i, j, h, cls] = 1
    lookup = np.concatenate((lookup, se), axis=1)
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
    core = dict(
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
    core.update(svcvalid=sm, policy=status, svcmatch=match)
    if targets:
        core.update(member=member, present=present, goals=goals)
    return core
