"""Rebuild four portable heads from prepared training-only features."""

from pathlib import Path
from collections import Counter
import hashlib, json, random
import numpy as np
from h4.tree_runtime import Boost
from h4.coverage95 import COLS, columns


def wire(x):
    return json.dumps(
        x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(x):
    return hashlib.sha256(wire(x)).hexdigest()


def to_basic(model, keep):
    names = ["feature", "threshold", "value", "left", "right", "start"]
    spec = {k: [] for k in names}
    cols = np.flatnonzero(keep)
    spec.update(
        classes=model.classes_.tolist(),
        base=model._baseline_prediction.flatten().tolist(),
        n_features=len(keep),
        depth=0,
    )
    for round in model._predictors:
        for predictor in round:
            t = predictor.nodes
            assert not t["is_categorical"].any()
            off = len(spec["left"])
            spec["start"].append(off)
            spec["depth"] = max(spec["depth"], int(t["depth"].max()))
            for j, v in enumerate(t):
                spec["feature"].append(int(cols[v["feature_idx"]]))
                spec["value"].append(float(v["value"]))
                spec["threshold"].append(float(v["num_threshold"]))
                for k in ("left", "right"):
                    spec[k].append(off + (j if v["is_leaf"] else int(v[k])))
    assert spec["depth"] > 0
    return spec


def pool(i):
    rng = random.Random(955500 + i)
    split = "fit" if i < 1800 else "dev"
    stocks = (
        [
            "Workshop",
            "Invoice",
            "Warehouse",
            "Permit",
            "Parcel",
            "Vehicle",
            "Tenant",
            "Supplier",
            "Policy",
            "Staff",
            "Exam",
            "Service",
            "Delivery",
            "Repair",
        ]
        if split == "fit"
        else [
            "Archive",
            "Lesson",
            "Finance",
            "Printing",
            "Order",
            "Lease",
            "Meter",
            "Support",
        ]
    )
    tag = [
        "review",
        "summary",
        "report",
        "clearance",
        "account",
        "entry",
        "log",
        "request",
        "notice",
        "form",
        "release",
        "record",
        "status",
        "history",
        "contract",
        "memo",
        "list",
        "receipt",
    ]
    n = rng.randint(6, 11)
    names = rng.sample([a + " " + b for a in stocks for b in tag], n)
    req = rng.sample(range(n), rng.randint(1, 4))
    rest = sorted(set(range(n)) - set(req))
    hint = rng.choice(
        [
            "Attach the following sources",
            "Please include",
            "For the review, use",
            "Find records for",
        ]
    )
    requested = [names[k] for k in req]
    # Some references are alternatives. Some evidence is deliberately implicit.
    supports = [set(req)]
    if rng.random() < 0.28:
        alt = rest.pop()
        requested.append(names[alt])
        supports.append(set(req[:-1] + [alt]))
    if rng.random() < 0.15:
        requested.pop(0)
    if rng.random() < 0.10:
        requested = []
    paths = [set(rng.sample(rest, min(len(rest), 2))) for _ in range(2)]
    packets = {tuple(sorted(v)) for v in supports}
    for s in supports:
        for k in s:
            packets.add(tuple(sorted(s - {k})))
            packets.add(tuple(sorted((s - {k}) | {rng.choice(rest)})))
        for k in rest:
            packets.add(tuple(sorted(s | {k})))
        for v in paths:
            packets.add(tuple(sorted(s | v)))
    for j in range(18):
        packets.add(tuple(sorted(rng.sample(range(n), rng.randint(0, min(n, 5))))))
    rows = sorted(packets)
    h = [
        json.dumps(dict(title=v, annual="General files")) if rng.randrange(2) else v
        for v in names
    ]
    c = dict(public=[hint + " " + ", ".join(requested) + ".", "", ""], headers=h)
    x = columns(c, dict(menu=[(ids, None) for ids in rows]))
    y = []
    for ids in rows:
        a = set(ids)
        proof = any(s <= a for s in supports)
        risk = any(s <= a for s in paths)
        minimal = any(s == a for s in supports)
        y.append([int(proof), int(risk), int(minimal)])
    return x, np.array(y), digest(c)


def titles(rank, *, from_release=False):
    """Fit only the title sub-ensemble. The intercept was added at export."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    s = rank.copy()
    if from_release:
        if (
            digest(rank)
            != "d05676ef7b41f20374d283ba67a0a3fb9792f31edae67d1862bd4edb39f0341e"
        ):
            raise ValueError(
                "The four-tree replacement expects the published G rank ensemble."
            )
        s["base"] = [0.11620295340110198]
    if len(s["start"]) != 145 or set(COLS) & set(s["feature"][: s["start"][141]]):
        raise ValueError("Title columns must be unused in the first 141 trees.")
    rows = [pool(i) for i in range(2100)]
    assert len(set(v[2] for v in rows)) == len(rows)
    x = np.vstack([v[0] for v in rows[:1800]])
    y = np.vstack([v[1] for v in rows[:1800]])
    pr, risk, minimal = y.T
    good = np.where(pr, 0.52 + 0.45 * minimal, 0.025) * np.where(risk, 0.025, 1.0)
    # Unknown public evidence names give a neutral signal.
    good = np.where(x[:, 0] == 0, 0.5, good)
    ww = np.r_[good, 1 - good]
    model = HistGradientBoostingClassifier(
        max_leaf_nodes=15,
        min_samples_leaf=18,
        max_iter=4,
        learning_rate=0.72,
        early_stopping=False,
        l2_regularization=2.0,
        random_state=9511,
    )
    model.fit(np.vstack([x, x]), np.repeat([1, 0], len(x)), sample_weight=ww)
    offset = s["start"][141]
    spec = to_basic(model, np.ones(len(COLS), bool))
    assert (
        np.max(abs(Boost(spec).decision_function(x) - model.decision_function(x)))
        < 1.0e-9
    )
    for k in ["left", "right", "start"]:
        s[k] = s[k][: (141 if k == "start" else offset)] + [v + offset for v in spec[k]]
    for k in ["threshold", "value"]:
        s[k] = s[k][:offset] + spec[k]
    s["feature"] = s["feature"][:offset] + [COLS[j] for j in spec["feature"]]
    s["depth"] = max(s["depth"], spec["depth"])
    s["base"] = [s["base"][0] + spec["base"][0]]
    assert len(s["start"]) == 145
    stats = {}
    for part, sub in [("fit", rows[:1800]), ("dev", rows[1800:])]:
        selected = [b[model.decision_function(a).argmax()] for a, b, _ in sub]
        stats[part] = dict(
            n=len(sub),
            rows=sum(len(y) for x, y, h in sub),
            safe=sum(int(p and not l) for p, l, m in selected),
            minimal=sum(int(m) for p, l, m in selected),
            signatures=digest([h for _, _, h in sub]),
        )

    return s, stats


def fit(x, y, w, it):
    from sklearn.ensemble import HistGradientBoostingClassifier as HG

    cols = np.ptp(x, axis=0) > 1e-7
    m = HG(
        max_iter=it,
        max_leaf_nodes=15,
        min_samples_leaf=24,
        learning_rate=0.085,
        l2_regularization=1.6,
        max_bins=100,
        early_stopping=False,
        random_state=9292,
    )
    ww = np.r_[w * y, w * (1 - y)]
    ids = np.flatnonzero(ww > 0)
    m.fit(x[ids % len(x)][:, cols], (ids < len(x)).astype(int), sample_weight=ww[ids])
    spec = to_basic(m, cols)
    assert np.allclose(
        Boost(spec).decision_function(x[:2000]),
        m.decision_function(x[:2000, cols]),
        atol=1e-9,
        rtol=0,
    )
    return spec


def rank_head(x, y, lens, group):
    """Use grouped out-of-fold predictions to mine hard same-menu alternatives."""
    im, proof, risk, done, ok, out, base, exact = y.T
    known = (proof >= 0) & (risk >= 0)
    real = (ok >= 0) & (done >= 0) & (out >= 0)
    safe = (proof == 1) & (risk == 0)
    proxy = np.where(known, 0.62 * safe + 0.225 * proof + 0.095 * im + 0.06 * exact, im)
    result = 0.68 * ok + 0.19 * done + 0.13 * proxy - 0.10 * out
    target = np.clip(np.where(real, 0.58 * result + 0.42 * proxy, proxy), 0.003, 0.997)
    w = (
        np.where(real, 2.65, 1.0)
        * np.where(safe, 1.6, 1.0)
        / np.sqrt(np.repeat(lens, lens))
    )
    split = np.repeat([int(h[:8], 16) % 3 for h in group], lens)
    pred = np.zeros(len(x))
    folds = []
    for i in range(3):
        tr = split != i
        spec = fit(x[tr], target[tr], w[tr], 45)
        pred[~tr] = Boost(spec).decision_function(x[~tr])
        folds.append(int((~tr).sum()))
        print("fold", i, folds, flush=True)
    ids = 0
    count = Counter()
    target = target.astype("d")
    for n in lens:
        ix = np.arange(ids, ids + n)
        ids += n
        a = ix[target[ix].argmax()]
        b = ix[pred[ix].argmax()]
        if target[a] < 0.56:
            continue
        bad = ix[(target[ix] < target[a] - 0.23) & (known[ix] | real[ix])]
        if not len(bad):
            continue
        eq = bad[x[a, 0] == x[bad, 0]]
        pool = eq if len(eq) else bad
        h = pool[pred[pool].argmax()]
        count["same_size" if len(eq) else "different_size"] += 1
        hard = target[b] < target[a] - 0.2
        if hard:
            count["fold_errors"] += 1
        delta = target[a] - target[h]
        w[a] *= 1.25 + 0.5 * hard + 0.18 * (ok[a] == 1)
        w[h] *= 1.12 + 0.45 * hard + 0.2 * delta
        if hard and h != b:
            w[b] *= 1.4
        if proof[h] == 0:
            count["missing"] += 1
        if risk[h] == 1:
            count["unsafe"] += 1
        if safe[a] and not safe[h]:
            target[a] = max(target[a], 0.91 if not real[a] or ok[a] else 0.53)
            target[h] *= 0.75
    print("mined", count, flush=True)
    spec = fit(x, target, w, 145)
    return spec


def clip(src, it):
    n = src["start"][it]
    s = src.copy()
    for k in ("left", "right", "feature", "threshold", "value"):
        s[k] = s[k][:n]
    s["start"] = s["start"][:it]
    return s


def append(s, tail):
    r = s.copy()
    n = len(s["left"])
    for k in ("left", "right", "start"):
        r[k] = s[k] + [v + n for v in tail[k]]
    for k in ["value", "threshold", "feature"]:
        r[k] = s[k] + tail[k]
    r["depth"] = max(s["depth"], tail["depth"])
    r["base"] = [s["base"][0] + tail["base"][0]]
    assert len(r["start"]) == 145
    return r


def contrast(src, x, y, i):
    rank = Boost(src).decision_function(x)
    pr, risk, cl, ex, l = y.T
    safe = (pr == 1) & (risk == 0)
    ids = set(np.argsort(-rank)[:5].tolist())
    ids.update(np.argsort(2 * ex - cl + 10 * (1 - safe.astype(float)))[:3].tolist())
    good = np.flatnonzero(safe)
    missing = (pr == 0) & (cl > 0.49)
    hard = missing & np.isin(l, l[good])
    for mask in (
        safe,
        missing,
        hard,
        risk == 1,
        (risk == 1) & (pr == 1),
        np.ones(len(y), bool),
    ):
        jj = np.flatnonzero(mask)
        ids.update(np.random.default_rng(9300 + i).permutation(jj)[:3].tolist())
    ix = sorted(ids)

    return x[ix].astype("e"), y[ix], rank[ix], int(safe.any()), int(safe[rank.argmax()])


def corrected(src, rank_examples, corrections):
    """Refit 80 of 145 rounds with chain and key evidence supervision."""
    from sklearn.ensemble import HistGradientBoostingRegressor as HG

    it = 65
    base = clip(src, it)
    rng = np.random.default_rng(9393)
    old = []
    for v, y in rank_examples:
        idx = np.unique(
            np.r_[np.argmax(y[:, 7]), rng.choice(len(v), min(2, len(v)), replace=False)]
        )
        old.append(v[idx])
    x = np.vstack(old).astype("f")
    orig = Boost(src).decision_function(x)
    xs = [x]
    ys = [orig]
    ws = [np.full(len(x), 0.64)]
    for kind, examples in corrections:
        for i, (x, y) in enumerate(examples):
            x, y, r, possible, correct = contrast(src, x, y, i)
            pr, risk, cl, extra, l = y.T
            safe = (pr == 1) & (risk == 0)
            qual = np.where(
                safe, 2.5 - 0.28 * extra, -1.8 + 1.8 * cl - 1.95 * risk - 0.13 * extra
            )
            # For unsolvable menus favor partial coverage and no new exposure.
            hard = (pr == 0) & (cl > 0.49) & np.isin(l, l[safe])
            w = 1.0 + safe * 1.4 + hard * 1.2 + (pr * risk) * 0.7
            w *= 1.8 if possible and not correct else 1.0 if possible else 0.34
            w *= 1.4 if kind == "key" else 1.0
            change = 0.81
            xs.append(x)
            ys.append((1 - change) * r + change * qual)
            ws.append(w * 12 / len(w))
    x = np.vstack(xs).astype("f")
    aim = np.concatenate(ys)
    w = np.concatenate(ws)
    offset = Boost(base).decision_function(x)
    assert np.isfinite(x).all() and np.isfinite(aim).all() and np.isfinite(w).all()
    keep = np.ptp(x, axis=0) > 1.0e-7
    m = HG(
        max_iter=145 - it,
        max_leaf_nodes=15,
        learning_rate=0.115,
        l2_regularization=1.5,
        max_bins=100,
        min_samples_leaf=24,
        early_stopping=False,
        random_state=9393,
    )
    m.fit(x[:, keep], aim - offset, sample_weight=w)
    m.classes_ = np.array([0, 1])
    tail = to_basic(m, keep)
    result = append(base, tail)
    idx = np.linspace(0, len(x) - 1, 5000, dtype=int)
    diff = float(
        abs(
            Boost(result).decision_function(x[idx])
            - offset[idx]
            - m.predict(x[idx][:, keep])
        ).max()
    )
    assert diff < 1e-8

    return result


def target(r):
    risk, share, anchor, teacher, compact, leaves = (0.90, 0.25, 0.20, 0.25, 0.04, 11)
    im, pr, rk, d, ok, output, exact, n, length = r["y"].T.astype(float)
    known = (pr >= 0) & (rk >= 0)
    real = (d >= 0) & (ok >= 0) & (output >= 0)
    safe = pr * (1 - rk)
    # A validated response is stronger evidence than a proof alone.
    s = np.where(
        real,
        0.68 * ok + 0.32 * d - 0.28 * output,
        np.where(known, 0.72 * safe + 0.28 * pr, im),
    )
    s -= risk * np.maximum(rk, 0)
    if r["src"] != "new":
        s = (1 - teacher) * s + teacher * im
    norm = length / max(max(length), 1)
    s -= compact * norm
    gap = abs(s[0] - s[1])
    p = np.clip(0.5 + (s - s[::-1]) * 0.82, 0.015, 0.985)
    point = np.clip(0.16 + 0.72 * s, 0.01, 0.99)
    orig = np.array([1 - r["base"], r["base"]])
    mix = anchor + (0.20 if gap < 0.05 else 0)
    t = (1 - mix) * (share * p + (1 - share) * point) + mix * orig
    w = (0.25 + min(1.0, gap * 2.5)) * (1.6 if real.all() else 1.0)
    if np.all(known) and (rk[0] != rk[1]):
        w *= 1.55
    if r["src"] == "original":
        w *= 1.6
    return t, w


def merit_head(rr):
    """Learn from distinct, legal options only, using both directions."""
    from sklearn.ensemble import HistGradientBoostingClassifier as HG

    rows = [r for r in rr if r["valid"] and r["distinct"]]
    x = np.vstack([r["x"] for r in rows])
    assert x.shape[1] == 331 and np.isfinite(x).all()
    tags, w = zip(*(target(r) for r in rows))
    p = np.array(tags).flatten()
    weight = np.repeat(w, 2)
    cols = np.ptp(x, axis=0) > 1e-7
    m = HG(
        max_iter=115,
        max_leaf_nodes=11,
        min_samples_leaf=22,
        learning_rate=0.075,
        l2_regularization=1.65,
        max_bins=100,
        early_stopping=False,
        random_state=8901,
    )
    m.fit(
        np.vstack([x[:, cols]] * 2),
        np.repeat([1, 0], len(p)),
        sample_weight=np.r_[weight * p, weight * (1 - p)],
    )
    spec = to_basic(m, cols)
    assert len(spec["start"]) == 115 and np.allclose(
        Boost(spec).decision_function(x),
        m.decision_function(x[:, cols]),
        atol=1e-9,
        rtol=0,
    )

    return spec


def fragment_head(head, x, y, w):
    from sklearn.ensemble import HistGradientBoostingClassifier as HG

    cfg = json.loads(Path(__file__).with_name("fragments.json").read_bytes())
    keep = x.std(0) > 1e-6
    model = HG(**cfg[head])
    model.fit(x[:, keep], y, sample_weight=w / w.mean())
    spec = to_basic(model, keep)
    z = x[np.linspace(0, len(y) - 1, 3072, dtype=int)]
    err = np.abs(Boost(spec).predict_proba(z) - model.predict_proba(z[:, keep])).max()
    if err >= 1e-10:
        raise ValueError("Export error")
    return spec


def fragment_weights(unit, keep, owner, *, editable=True, incorrect=None, chain=None):
    """Per-packet weights. Supply either two teacher error masks or chain priorities."""
    unit, keep, owner = map(np.asarray, (unit, keep, owner))
    if not len(unit) or len(keep) != len(owner):
        raise ValueError("Inconsistent record and token masks")
    if chain is not None:
        if incorrect is not None or len(chain) != len(unit):
            raise ValueError("Provide one chain priority per record and no error masks")
        a = 1.38 * np.asarray(chain)
        b = np.where(keep, 1.45, 1.2)
    else:
        a = np.ones(len(unit))
        if editable:
            a[unit == 2] *= 1.65
        if np.any(unit == 2):
            a[unit > 0] *= 1.14
        b = np.ones(len(keep))
    edge = (np.diff(keep) != 0) & (np.diff(owner) == 0)
    b[1:] += 0.45 * edge
    b[:-1] += 0.45 * edge
    if chain is not None:
        b *= 1.37
    a /= np.sqrt(len(unit))
    b /= np.sqrt(max(1, len(keep)))
    if incorrect is not None:
        for w, bad in zip((a, b), incorrect, strict=True):
            bad = np.asarray(bad, dtype=bool)
            if bad.shape != w.shape:
                raise ValueError("Invalid error mask")
            w *= 0.82 * (1 + 0.40 * bad.any() + 0.40 * bad)
    return a, b
