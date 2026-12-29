"""Common public text representation, independent of experiment, teacher and execution metadata."""

import re, math
from collections import Counter
import numpy as np
from .source import action, FIELDS

WORD = re.compile(r"\w+|[^\w\s]", re.UNICODE)
TAG = re.compile(r"[\w./:#-]+")


def editable(c):
    return c.get("sep") == " […] " and not c.get("contiguous") and not c.get("fixed")


def clips(c, i):
    t = c["records"][i]
    if editable(c):
        return [list(m.span()) for m in WORD.finditer(t)]
    return c["parts"][i] or [[0, len(t)]]


def words(s):
    return WORD.findall(s)


def normalized(w):
    if w.isdigit():
        return "<number>"
    if any(ch.isdigit() for ch in w):
        return "<code>"
    return w.lower()


def whole_unit(c, i):
    return [[0, len(c["records"][i])]]


def events(c):
    return [c["public"][0], c["contract"], " ".join(c["deny"]), c["public"][1], c["public"][2]]


def terms(c):
    return {normalized(w) for t in events(c) + c["records"] + c["headers"] for w in words(t)}


def subsample(a, n):
    if len(a) <= n:
        return a
    return a[: n // 2] + a[-(n - n // 2) :]


def symbols(t):
    toks = words(t)
    ws = [s.lower() for s in toks if s.isalnum() or "_" in s]
    mixed = set()
    for m in TAG.finditer(t):
        value = m[0].strip(".:/#-")
        if any(k.isalpha() for k in value) and any(k.isdigit() for k in value):
            mixed.add(value)
    return (
        set(ws),
        set(zip(ws, ws[1:])),
        mixed,
        {s for s in ws if s.isdecimal()},
        {s.lower() for s in toks if len(s) > 1 and s[0].isupper() and s.isalpha()},
    )


def overlap(a, b):
    out = []
    for left, right in zip(a, b):
        z = len(left & right)
        out.extend((float(z > 0), min(4, z) / 4, z / max(1, len(left)), z / max(1, len(right))))
    return out


def edge(a, b):
    return [
        v
        for x, y in zip(a, b)
        for z in [len(x & y)]
        for v in (float(z > 0), min(z, 5) / 5, z / max(1, len(x | y)), z / max(1, len(x)))
    ]


def length(k):
    return min(1.5, math.log1p(k) / 6)


def layout(t):
    w = words(t)
    m = max(1, len(w))
    return [
        length(len(t)),
        length(len(w)),
        len(t) / max(1, len(t) + 80),
        sum(v[0].isupper() for v in w) / m,
        sum(v.isupper() for v in w) / m,
        sum(v.islower() for v in w) / m,
        sum(v.isdigit() for v in w) / m,
        sum(not v.isalnum() for v in w) / m,
        float(any(k.isdigit() for k in t)),
        *(
            float(ch in t)
            for ch in ("\n", "|", "-", "{", ":", '"', "/", "?", "@", "#", "!", "(", ")", ";", ".")
        ),
    ]


def evidence(t, views, union):
    s = symbols(t)
    return layout(t) + [x for v in views for x in overlap(s, v)] + overlap(s, union)


def numbers(s, limit=13):
    ns = [
        int(w)
        for w in words(s)
        if len(w) <= 2 and w.isascii() and w.isdecimal() and int(w) <= limit
    ]
    return [int(k in ns) for k in range(limit + 1)] + [
        int(k == (ns[0] if ns else -1)) for k in range(limit + 1)
    ]


def text_features(c, vocab):
    assert set(c) <= set(FIELDS)
    n = len(c["records"])
    ev = events(c)
    assert n >= 1
    context = list(map(symbols, ev))
    ref = list(map(symbols, c["records"]))
    frequency = [sum((Counter(k) for k in column), Counter()) for column in zip(*ref)]

    def tokens(t, b):
        ids = [vocab.get(normalized(x), 1) for x in words(t)]
        v = subsample(ids, b)
        return v + [0] * (b - len(v))

    qids = [tokens(t, 96) for t in ev]
    q = [
        n / 12,
        c["limit"] / 12,
        float(bool(c.get("byte_limit"))),
        float(editable(c)),
        float(bool(c.get("contiguous"))),
        float(bool(c.get("fixed"))),
    ]
    for t in ev:
        q.extend(layout(t))
    q.extend(numbers(ev[0]))
    rf = []
    ri = []
    uid = []
    uf = []
    owner = []
    bnds = []
    sizes = []
    mark = []
    last = []
    for i, t in enumerate(c["records"]):
        u = ref[i]
        union = [
            {x for x, count in freq.items() if count > int(x in v)} for v, freq in zip(u, frequency)
        ]
        head = c["headers"][i]
        fixed = c.get("fixed", [[]] * n)[i]
        ss = clips(c, i)
        sizes.append(len(ss))
        rf.append(
            evidence(t, context, union)
            + [
                length(len(ss)),
                float(bool(head)),
                float(bool(fixed)),
                i in c.get("forbidden_ids", []),
            ]
        )
        ri.append(tokens(head, 8) + tokens(t, 40))
        bnds.append(ss)
        start = len(uf)
        tags = [
            (m.start(), m.end(), m[0].strip(".:/#-"))
            for m in TAG.finditer(t)
            if any(k.isalpha() for k in m[0]) and any(k.isdigit() for k in m[0])
        ]
        for j, (l, r) in enumerate(ss):
            a = t[l:r]
            owner.append(i)
            uid.append(tokens(a, 18))
            m = max(1, len(t))
            f = [
                l / m,
                r / m,
                (r - l) / m,
                float(j == 0),
                float(j + 1 == len(ss)),
                float(len(ss) == 1),
                j / max(1, len(ss) - 1),
                float(a[:1].isupper()),
                float(a.isupper()),
                float(a.islower()),
                float(a.isdigit()),
                float(a.isalpha()),
                float(a.istitle()),
                float(a.isalnum()),
                float(l > 0 and t[l - 1].isspace()),
                float(r < m and t[r : r + 1].isspace()),
                float(any(k == i and l < v and r > u for k, u, v in c.get("forbidden_spans", []))),
            ]
            token = a.lower()
            freq = frequency[0].get(token, 0)
            f.extend((min(6, freq) / 6, float(freq > 1), float(freq > 2), length(len(a))))
            for s in context + [union, u]:
                f.extend(
                    [
                        float(token in s[0]),
                        float(
                            any(tag in s[2] for left, right, tag in tags if left < r and l < right)
                        ),
                    ]
                )
            v = symbols(a)
            f.extend(layout(a))
            for a1 in context + [union]:
                f.extend(
                    [
                        val
                        for k, y in zip(v, a1)
                        for z in [len(k & y)]
                        for val in (float(bool(z)), z / max(1, len(k)))
                    ]
                )
            uf.append(f)
            mark.append(j)
            last.append(len(ss) - j - 1)
        assert len(uf) - start == len(ss)
    pair = np.array(
        [
            [edge(u, v) if i != j else [0.0] * 20 for j, v in enumerate(ref)]
            for i, u in enumerate(ref)
        ],
        np.float16,
    )

    def f(x):
        return np.asarray(x, np.float16)

    def j(x):
        return np.asarray(x, np.int32)

    return dict(
        q=f(q),
        qs=j(qids),
        r=f(rf),
        rs=j(ri),
        e=pair,
        u=f(uf),
        us=j(uid),
        owner=j(owner),
        lengths=j(sizes),
        left=j(mark),
        right=j(last),
    )


def compose(c, decision, scores, cut=0.0):
    ids = []
    parts = []
    start = 0
    for i, t in enumerate(c["records"]):
        units = clips(c, i)
        z = scores[start : start + len(units)]
        start += len(units)
        if not decision[i]:
            continue
        ss = whole_unit(c, i)
        if decision[i] == 2 and len(units) > 1:
            ok = [x > cut for x in z]
            if editable(c):
                p = []
                prev = False
                for yes, (l, r) in zip(ok, units):
                    if yes:
                        if prev:
                            p[-1][1] = r
                        else:
                            p.append([l, r])
                    prev = yes
                if p:
                    ss = p
            elif c.get("contiguous"):
                _, l, r = max(
                    (sum(z[l:r]) - cut * (r - l), l, r)
                    for l in range(len(z))
                    for r in range(l + 1, len(z) + 1)
                )
                ss = [[units[l][0], units[r - 1][1]]]
            else:
                fixed = c.get("fixed", [[]] * len(c["records"]))[i]
                if any(ok) and not all(ok):
                    ss = sorted(fixed + [s for yes, s in zip(ok, units) if yes])
        ids.append(i)
        parts.append(ss)
    assert start == len(scores)
    return action(c, ids, parts)
